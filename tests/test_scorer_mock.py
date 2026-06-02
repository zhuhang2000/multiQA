"""使用 MockVLMScorer 测试四维打分流程。"""

from qa_quality_scorer.model import MockVLMScorer
from qa_quality_scorer.schema import QAItem, ScoreVector
from qa_quality_scorer.scorer import FourComponentScorer


def _item() -> QAItem:
    return QAItem(
        id="001",
        image_path="path/to/image.png",
        text="this is some context text about a cat",
        question="what animal is in the image",
        answer="a cat",
        qtype="open",
    )


def test_score_returns_four_components_in_range():
    scorer = FourComponentScorer(vlm=MockVLMScorer(), perturb_k=3)
    sv = scorer.score(_item())

    assert isinstance(sv, ScoreVector)
    values = sv.to_list()
    assert len(values) == 4
    for v in values:
        assert 0.0 <= v <= 1.0


def test_score_text_only_item():
    # 无图样本也应能正常打分。
    item = QAItem(
        id="002",
        image_path=None,
        text="context only",
        question="q",
        answer="ans",
    )
    scorer = FourComponentScorer(vlm=MockVLMScorer())
    sv = scorer.score(item)
    for v in sv.to_list():
        assert 0.0 <= v <= 1.0
