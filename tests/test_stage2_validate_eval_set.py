"""validate_eval_set 测试：硬错误（单类别/非法 label/重复 id）与软提醒。"""

from __future__ import annotations

import json
import os

import pytest

from stage2_benchmark.eval_set import EvalItem
from stage2_benchmark.validate_eval_set import main as validate_main
from stage2_benchmark.validate_eval_set import validate_items


def _item(id_, label, **kw):
    return EvalItem(
        id=id_, image_path=kw.get("image_path"), text=kw.get("text"),
        question="q?", answer="a", reference_answer=kw.get("reference_answer"),
        qtype=kw.get("qtype", "choice"), label=label, source=kw.get("source", "rule"),
        tags=kw.get("tags", ["normal"]), failure_type=kw.get("failure_type"),
    )


def test_healthy_set_has_no_errors():
    items = [_item("a", 1), _item("b", 0, failure_type="wrong_answer")]
    errors, warnings, stats = validate_items(items)
    assert errors == []
    assert stats["n_pos"] == 1 and stats["n_neg"] == 1


def test_single_class_is_error():
    items = [_item("a", 1), _item("b", 1)]
    errors, _, _ = validate_items(items)
    assert any("ROC-AUC" in e for e in errors)


def test_no_labeled_is_error():
    items = [_item("a", None), _item("b", None)]
    errors, _, _ = validate_items(items)
    assert any("已标注" in e for e in errors)


def test_illegal_label_is_error():
    items = [_item("a", 1), _item("b", 2)]  # 2 非法
    errors, _, _ = validate_items(items)
    assert any("label 非法" in e for e in errors)


def test_duplicate_id_is_error():
    items = [_item("dup", 1), _item("dup", 0)]
    errors, _, _ = validate_items(items)
    assert any("重复 id" in e for e in errors)


def test_skew_and_unlabeled_are_warnings_not_errors():
    items = [_item(f"p{i}", 1) for i in range(10)] + [_item("n0", 0), _item("u0", None)]
    errors, warnings, _ = validate_items(items)
    assert errors == []  # 能跑
    assert any("配比" in w for w in warnings)
    assert any("未标注" in w for w in warnings)


def test_min_per_class_threshold():
    items = [_item("a", 1), _item("b", 0)]
    errors, _, _ = validate_items(items, min_per_class=2)
    assert any("正负类样本不足" in e for e in errors)


def test_cli_exits_nonzero_on_bad_set(tmp_path):
    path = tmp_path / "bad.jsonl"
    rows = [
        {"id": "a", "question": "q", "answer": "x", "label": 1},
        {"id": "b", "question": "q", "answer": "y", "label": 1},  # 单类别
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit):
        validate_main(["--eval-set", str(path)])


def test_cli_passes_on_template(tmp_path):
    """随仓库的模板文件本身应当通过校验（无硬错误）。"""
    template = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "eval_set_labeled.template.jsonl"
    )
    items_main = validate_main  # 不抛 SystemExit 即通过
    items_main(["--eval-set", template])
