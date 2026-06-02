"""schema.py 的最小测试。"""

from qa_quality_scorer.schema import ScoreVector


def test_score_vector_to_list_order():
    sv = ScoreVector(s_vis=0.1, s_txt=0.2, s_stab=0.3, s_recon=0.4)
    assert sv.to_list() == [0.1, 0.2, 0.3, 0.4]


def test_score_vector_to_dict():
    sv = ScoreVector(s_vis=0.1, s_txt=0.2, s_stab=0.3, s_recon=0.4)
    assert sv.to_dict() == {
        "s_vis": 0.1,
        "s_txt": 0.2,
        "s_stab": 0.3,
        "s_recon": 0.4,
    }
