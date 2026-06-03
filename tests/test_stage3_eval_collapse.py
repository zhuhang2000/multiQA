"""eval_down.py 与 collapse_mon.py 测试：分层跑分、污染检查、S_vis 复用。"""

from __future__ import annotations

from qa_quality_scorer.schema import QAItem
from stage3_eval.collapse_mon import MockProbeModel, measure_visual_dependence
from stage3_eval.eval_down import (
    Benchmark,
    BenchItem,
    MockInferenceRunner,
    accuracy,
    accuracy_by_qtype,
    check_contamination,
    evaluate,
)


def _bench():
    items = [
        BenchItem(id="b1", image_path=None, text=None, question="2+2?", gt="4", qtype="numeric"),
        BenchItem(id="b2", image_path=None, text=None, question="cat?", gt="A", qtype="choice"),
        BenchItem(id="b3", image_path=None, text=None, question="sky color?", gt="blue", qtype="open"),
    ]
    return Benchmark(name="demo", items=items)


def test_accuracy_perfect_and_by_qtype():
    bench = _bench()
    runner = MockInferenceRunner()  # 返回 gt -> 全对
    preds = runner("adapter", bench)
    assert accuracy(preds, bench) == 1.0
    by = accuracy_by_qtype(preds, bench)
    assert by["numeric"]["acc"] == 1.0
    assert by["choice"]["n"] == 1


def test_accuracy_with_wrong_answers():
    bench = _bench()
    runner = MockInferenceRunner(wrong_ids={"b1"})
    preds = runner("adapter", bench)
    assert abs(accuracy(preds, bench) - 2 / 3) < 1e-9
    by = accuracy_by_qtype(preds, bench)
    assert by["numeric"]["acc"] == 0.0


def test_evaluate_layers_output():
    bench = _bench()
    res = evaluate("adapter", [bench], MockInferenceRunner())
    assert res["demo"]["overall"] == 1.0
    assert "by_qtype" in res["demo"]
    assert res["demo"]["n"] == 3


def test_open_question_token_f1_tolerance():
    bench = Benchmark(
        name="t",
        items=[BenchItem(id="o1", image_path=None, text=None,
                         question="q", gt="a blue car", qtype="open")],
    )
    # 预测措辞略不同但 token 高度重叠，开放题应判对。
    assert accuracy({"o1": "blue car"}, bench) == 1.0


def test_contamination_detects_text_and_image_overlap(tmp_path):
    train = [
        QAItem(id="t1", image_path="shared.png", text=None,
               question="what is the capital of france", answer="paris"),
    ]
    bench = [
        # 文本几乎相同 -> 文本命中。
        BenchItem(id="b1", image_path=None, text=None,
                  question="what is the capital of france", gt="paris"),
        # 图像路径相同（文件不存在，按路径指纹比对）-> 图像命中。
        BenchItem(id="b2", image_path="shared.png", text=None, question="totally different", gt="x"),
        # 干净样本。
        BenchItem(id="b3", image_path="other.png", text=None, question="unrelated query here", gt="y"),
    ]
    rep = check_contamination(train, bench)
    assert rep["n_contaminated"] == 2
    assert rep["text_overlap"] == 1
    assert rep["image_overlap"] == 1
    assert abs(rep["overlap_rate"] - 2 / 3) < 1e-9


def test_clean_sets_have_zero_overlap():
    train = [QAItem(id="t1", image_path="a.png", text=None, question="alpha beta gamma", answer="x")]
    bench = [BenchItem(id="b1", image_path="b.png", text=None, question="delta epsilon zeta", gt="y")]
    rep = check_contamination(train, bench)
    assert rep["overlap_rate"] == 0.0


def test_measure_visual_dependence_positive_with_mock():
    probe = [
        QAItem(id="p1", image_path="x.png", text="some context here", question="what is shown?", answer="a"),
        QAItem(id="p2", image_path="y.png", text="another context", question="describe image", answer="b"),
    ]
    rep = measure_visual_dependence(MockProbeModel(), probe)
    # 遮图改变答案 -> S_vis > 0（健康：依赖图）。
    assert rep["s_vis_mean"] > 0.0
    assert rep["n"] == 2
