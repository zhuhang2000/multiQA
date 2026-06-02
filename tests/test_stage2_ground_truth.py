"""测试 eval_set/ground_truth.py。

覆盖：choice / numeric / blank 规则判定、缺少 reference_answer 时返回 None、
确认文件不依赖任何模型模块。
"""

from __future__ import annotations

import inspect
import importlib

import pytest

from stage2_benchmark.eval_set import EvalItem
from stage2_benchmark.eval_set.ground_truth import (
    CompositeGroundTruthProvider,
    ExistingLabelProvider,
    RuleBasedProvider,
    apply_ground_truth,
)


def _item(**kwargs) -> EvalItem:
    defaults = dict(
        id="x", image_path=None, text="ctx", question="q?",
        answer="A", reference_answer="A", qtype="choice",
        label=None, source="rule",
    )
    defaults.update(kwargs)
    return EvalItem(**defaults)


# ----------------------------------------------------------------- choice

class TestChoice:
    def setup_method(self):
        self.p = RuleBasedProvider()

    def test_exact_match(self):
        assert self.p.get_label(_item(answer="A", reference_answer="A")) == 1

    def test_case_insensitive(self):
        assert self.p.get_label(_item(answer="a", reference_answer="A")) == 1

    def test_wrong_answer(self):
        assert self.p.get_label(_item(answer="B", reference_answer="A")) == 0

    def test_trailing_period(self):
        assert self.p.get_label(_item(answer="A.", reference_answer="A")) == 1

    def test_no_reference_returns_none(self):
        assert self.p.get_label(_item(reference_answer=None)) is None


# ---------------------------------------------------------------- numeric

class TestNumeric:
    def setup_method(self):
        self.p = RuleBasedProvider(abs_tol=0.01, rel_tol=0.05)

    def test_exact(self):
        assert self.p.get_label(_item(answer="42", reference_answer="42", qtype="numeric")) == 1

    def test_within_abs_tol(self):
        assert self.p.get_label(_item(answer="10.005", reference_answer="10.0", qtype="numeric")) == 1

    def test_within_rel_tol(self):
        assert self.p.get_label(_item(answer="100", reference_answer="102", qtype="numeric")) == 1

    def test_outside_tol(self):
        assert self.p.get_label(_item(answer="10", reference_answer="20", qtype="numeric")) == 0

    def test_non_parseable(self):
        # 无法提取数字时返回 None。
        assert self.p.get_label(_item(answer="N/A", reference_answer="42", qtype="numeric")) is None


# ------------------------------------------------------------------ blank

class TestBlank:
    def setup_method(self):
        self.p = RuleBasedProvider(blank_f1_threshold=0.5)

    def test_exact_match(self):
        assert self.p.get_label(_item(answer="Paris", reference_answer="paris", qtype="blank")) == 1

    def test_partial_overlap_above_threshold(self):
        # "New York" vs "New York City" → token overlap 足够高。
        assert self.p.get_label(
            _item(answer="New York", reference_answer="New York City", qtype="blank")
        ) == 1

    def test_no_overlap(self):
        assert self.p.get_label(_item(answer="dog", reference_answer="cat", qtype="blank")) == 0


# --------------------------------------------------------------- composite

def test_existing_label_wins():
    item = _item(label=1, answer="B", reference_answer="A")  # rule 会判 0，但 label=1 优先
    p = CompositeGroundTruthProvider()
    assert p.get_label(item) == 1


def test_apply_ground_truth_updates_items():
    items = [_item(id="x", answer="A", reference_answer="A", label=None)]
    result = apply_ground_truth(items, RuleBasedProvider())
    assert result[0].label == 1


# ----------------------------------------- 确认不依赖任何模型相关模块

def test_no_model_imports_in_ground_truth():
    """检查没有实际 import 语句（注释中提及不算）。"""
    mod = importlib.import_module("stage2_benchmark.eval_set.ground_truth")
    source = inspect.getsource(mod)
    # 只检查真正的 import 语句，不误判注释。
    forbidden_imports = [
        "import openai", "import anthropic", "import transformers",
        "import vllm", "import google", "from openai", "from anthropic",
        "from transformers", "from vllm", "from google",
    ]
    for stmt in forbidden_imports:
        assert stmt not in source, f"ground_truth.py 不应含 {stmt!r}"
