"""Scorer 注册表：按名称查找 scorer 类。

需要复杂依赖的 scorer 使用延迟注册，避免缺失依赖时全局报错。
"""

from __future__ import annotations

from .base import MockScorer

SCORER_REGISTRY: dict[str, type] = {
    "mock": MockScorer,
}


def _try_register() -> None:
    """延迟注册所有可选 scorer，import 失败时静默跳过。"""
    _candidates = [
        ("ours_calibrated", "stage2_benchmark.scorers.ours", "OursCalibratedScorer"),
        ("rc2", "stage2_benchmark.scorers.rc2", "RC2CycleScorer"),
        ("majority", "stage2_benchmark.scorers.majority", "MajorityVoteScorer"),
        ("vloop", "stage2_benchmark.scorers.vloop", "VLoopScorer"),
        ("strong_api", "stage2_benchmark.scorers.strong_api", "StrongAPIScorer"),
        ("strong_api_mock", "stage2_benchmark.scorers.strong_api", "MockStrongAPIScorer"),
    ]
    for key, module_path, class_name in _candidates:
        try:
            import importlib
            mod = importlib.import_module(module_path)
            SCORER_REGISTRY[key] = getattr(mod, class_name)
        except (ImportError, AttributeError):
            pass


_try_register()
