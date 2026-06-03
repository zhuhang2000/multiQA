"""prepare_data.py 测试：图像占位符与 images 数量匹配、纯文本不带图。"""

from __future__ import annotations

import json

from qa_quality_scorer.schema import QAItem
from stage3_eval.prepare_data import IMAGE_TOKEN, prepare_dataset, to_sharegpt, to_swift


def test_sharegpt_with_image_has_matching_token_and_images():
    item = QAItem(id="1", image_path="img/a.png", text="ctx", question="Q?", answer="A")
    rec = to_sharegpt(item)
    user = rec["messages"][0]["content"]
    assert rec["messages"][0]["role"] == "user"
    assert rec["messages"][1]["content"] == "A"
    # 占位符数量必须与 images 数量一致（否则 LLaMA-Factory 报错）。
    assert user.count(IMAGE_TOKEN) == len(rec["images"]) == 1
    assert "ctx" in user and "Q?" in user


def test_sharegpt_text_only_has_no_image_field():
    item = QAItem(id="2", image_path=None, text="ctx", question="Q?", answer="A")
    rec = to_sharegpt(item)
    assert "images" not in rec
    assert IMAGE_TOKEN not in rec["messages"][0]["content"]


def test_image_root_join_and_slash_normalization():
    item = QAItem(id="3", image_path="a.png", text=None, question="Q?", answer="A")
    rec = to_sharegpt(item, image_root="data\\imgs")
    assert rec["images"] == ["data/imgs/a.png"]


def test_swift_format():
    item = QAItem(id="4", image_path="a.png", text="ctx", question="Q?", answer="A")
    rec = to_swift(item)
    assert rec["response"] == "A"
    assert rec["images"] == ["a.png"]
    assert IMAGE_TOKEN in rec["query"]


def test_prepare_dataset_writes_json_and_stats(tmp_path):
    items = [
        QAItem(id="1", image_path="a.png", text=None, question="Q1?", answer="A1"),
        QAItem(id="2", image_path=None, text="t", question="Q2?", answer="A2"),
    ]
    out = tmp_path / "train_ours.json"
    stats = prepare_dataset(items, str(out), fmt="sharegpt")
    assert stats["n_total"] == 2
    assert stats["n_image"] == 1
    assert stats["n_text_only"] == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data) == 2
