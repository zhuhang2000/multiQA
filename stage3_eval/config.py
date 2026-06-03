"""配置护城河：单点控制训练超参，结构上保证三组对照唯一变量是数据来源。

核心约束（实验成立的根）：
    base_train.yaml 是所有训练超参的【唯一来源】。experiment.yaml 的每组只能
    描述「数据怎么来」（method / dataset / note），不能出现任何训练超参。

强制方式：
    - 把 base_train.yaml 的键集合视为「训练超参白名单」。
    - 加载某组时，若该组配置出现白名单里的键（或非法键），直接 ValueError。
    - 每组最终的训练配置 = deepcopy(base) ∪ {dataset}，三组除 dataset 外逐键相同。
    - assert_groups_identical 提供运行期再核验，把「三组超参一致」写成可断言的事实。

本模块只依赖标准库 + PyYAML，保持稳定、无副作用，不被上层反向依赖。
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Optional

_YAML_IMPORT_ERROR = (
    "stage3_eval.config 需要 PyYAML。请先安装：pip install pyyaml"
)

# 每组配置里【唯一允许】出现的键。除此之外的任何键都视为越界（尤其是训练超参）。
ALLOWED_GROUP_KEYS: set[str] = {"method", "dataset", "note"}


def _require_yaml():
    """导入 PyYAML，缺失时抛出清晰错误（对齐 calibrate.py 的 _require_sklearn 风格）。"""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(_YAML_IMPORT_ERROR) from exc
    return yaml


def load_yaml(path: str) -> dict:
    """读取一个 YAML 文件为 dict。空文件返回空 dict。"""
    yaml = _require_yaml()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是映射(dict)，实际为 {type(data).__name__}。")
    return data


@dataclass
class GroupConfig:
    """单个对照组的配置。

    Attributes:
        method: 数据筛选方法（random / ours / strong_api）。这是组间唯一变量。
        dataset: 该组训练数据文件（prepare 后的 train_{method}.json）。
        note: 人类可读说明，仅用于日志/报告，不影响训练。
        train_config: 该组最终的训练超参 = base ∪ {dataset}。除 dataset 外三组逐键相同。
    """

    method: str
    dataset: Optional[str] = None
    note: str = ""
    train_config: dict = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """整轮实验的配置。"""

    base_config: dict
    candidate_pool: str
    n_target: int
    filter_seed: int
    train_backend: str
    output_root: str
    benchmarks: list[str]
    probe_set: Optional[str]
    groups: list[GroupConfig]

    def group_output_dir(self, method: str) -> str:
        """某组的输出目录 results/{method}/。"""
        return os.path.join(self.output_root, method)


def _check_group_keys(raw_group: dict, base_keys: set[str], idx: int) -> None:
    """结构化护城河：拒绝组内出现训练超参或任何非法键。

    Args:
        raw_group: experiment.yaml 里某组的原始 dict。
        base_keys: base_train.yaml 的键集合（训练超参白名单）。
        idx: 组序号，用于报错定位。

    Raises:
        ValueError: 组内出现训练超参，或出现不在 ALLOWED_GROUP_KEYS 的未知键。
    """
    group_keys = set(raw_group.keys())

    # 1) 最致命的一类：组内偷偷塞训练超参 -> 破坏「唯一变量」铁律。
    leaked = group_keys & base_keys
    if leaked:
        raise ValueError(
            f"第 {idx} 组配置出现训练超参 {sorted(leaked)}，违反对照实验铁律。"
            f"训练超参只能在 base_train.yaml 单点修改，三组强制一致，"
            f"组内仅允许 {sorted(ALLOWED_GROUP_KEYS)}。"
        )

    # 2) 其它未知键：可能是手滑写错，宁可早失败。
    unknown = group_keys - ALLOWED_GROUP_KEYS
    if unknown:
        raise ValueError(
            f"第 {idx} 组配置出现未知键 {sorted(unknown)}，"
            f"组内仅允许 {sorted(ALLOWED_GROUP_KEYS)}。"
        )

    if "method" not in raw_group:
        raise ValueError(f"第 {idx} 组缺少必需键 'method'。")


def load_experiment(path: str) -> ExperimentConfig:
    """加载并校验整轮实验配置。

    会做的事：
        1. 读 experiment.yaml，再按 base 字段读 base_train.yaml。
        2. 对每组施加护城河校验（_check_group_keys）。
        3. 为每组生成 train_config = base ∪ {dataset}，使「三组除数据外完全一致」
           成为构造出来的事实，而非靠人维护。

    Args:
        path: experiment.yaml 路径。

    Returns:
        校验通过的 ExperimentConfig。

    Raises:
        ValueError: 配置缺字段、组内出现训练超参或非法键。
    """
    exp = load_yaml(path)
    exp_dir = os.path.dirname(os.path.abspath(path))

    base_rel = exp.get("base")
    if not base_rel:
        raise ValueError("experiment.yaml 缺少 'base'（指向 base_train.yaml）。")
    base_path = base_rel if os.path.isabs(base_rel) else os.path.join(exp_dir, base_rel)
    base_config = load_yaml(base_path)
    base_keys = set(base_config.keys())
    if not base_keys:
        raise ValueError(f"base 配置 {base_path} 为空，至少应包含训练超参。")

    raw_groups = exp.get("groups") or []
    if not raw_groups:
        raise ValueError("experiment.yaml 的 'groups' 为空，至少需要一组。")

    groups: list[GroupConfig] = []
    seen_methods: set[str] = set()
    for idx, raw in enumerate(raw_groups):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {idx} 组必须是映射(dict)。")
        _check_group_keys(raw, base_keys, idx)

        method = str(raw["method"])
        if method in seen_methods:
            raise ValueError(f"method '{method}' 重复，每组方法必须唯一。")
        seen_methods.add(method)

        # 该组训练配置：从 base 拷贝，唯一允许补充的是 dataset（数据来源）。
        train_config = copy.deepcopy(base_config)
        dataset = raw.get("dataset")
        if dataset is not None:
            train_config["dataset"] = dataset

        groups.append(
            GroupConfig(
                method=method,
                dataset=dataset,
                note=str(raw.get("note", "")),
                train_config=train_config,
            )
        )

    return ExperimentConfig(
        base_config=base_config,
        candidate_pool=exp.get("candidate_pool", ""),
        n_target=int(exp.get("n_target", 0)),
        filter_seed=int(exp.get("filter_seed", 42)),
        train_backend=str(exp.get("train_backend", "mock")),
        output_root=str(exp.get("output_root", "stage3_eval/results")),
        benchmarks=list(exp.get("benchmarks") or []),
        probe_set=exp.get("probe_set"),
        groups=groups,
    )


def assert_groups_identical(groups: list[GroupConfig]) -> None:
    """运行期再核验：三组训练超参除 dataset 外逐键相同，否则断言失败。

    把「唯一变量是数据来源」从约定升级为可断言的事实，供 train_lora 在真正
    起训前调用，杜绝任何中途被改动的可能。

    Raises:
        AssertionError: 任意两组在 dataset 之外存在超参差异。
    """
    if len(groups) < 2:
        return

    def _strip(cfg: dict) -> dict:
        c = dict(cfg)
        c.pop("dataset", None)
        return c

    ref = _strip(groups[0].train_config)
    for g in groups[1:]:
        cur = _strip(g.train_config)
        if cur != ref:
            diff_keys = sorted(
                k for k in set(ref) | set(cur) if ref.get(k) != cur.get(k)
            )
            raise AssertionError(
                f"组 '{g.method}' 与组 '{groups[0].method}' 的训练超参在 "
                f"{diff_keys} 上不一致，违反对照实验铁律。"
            )
