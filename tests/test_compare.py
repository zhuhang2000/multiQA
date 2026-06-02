"""compare.py 的最小测试。"""

from qa_quality_scorer.compare import (
    answer_distance,
    confidence_drop,
    exact_match_score,
    normalize_text,
    question_distance,
    token_f1_score,
)


def test_normalize_text():
    assert normalize_text("  Hello,  WORLD!! ") == "hello world"


def test_exact_match_score():
    assert exact_match_score("a cat", "A CAT") == 1.0
    assert exact_match_score("a cat", "a dog") == 0.0


def test_token_f1_score_range_and_values():
    assert token_f1_score("a b c", "a b c") == 1.0
    assert token_f1_score("a b c", "x y z") == 0.0
    partial = token_f1_score("a b c", "a b d")
    assert 0.0 < partial < 1.0


def test_token_f1_empty():
    assert token_f1_score("", "") == 1.0
    assert token_f1_score("a", "") == 0.0


def test_distance_in_range():
    for fn in (answer_distance, question_distance):
        d_same = fn("a b c", "a b c")
        d_diff = fn("a b c", "x y z")
        assert d_same == 0.0
        assert d_diff == 1.0
        assert 0.0 <= fn("a b c", "a b d") <= 1.0


def test_confidence_drop_positive_when_full_more_confident():
    # 完整输入更自信（-1.0），消融后变差（-3.0）→ 置信度下降，返回 > 0。
    d = confidence_drop(-1.0, -3.0)
    assert 0.0 < d < 1.0


def test_confidence_drop_zero_when_ablation_not_worse():
    # 消融后不降反升（或持平）→ 返回 0.0。
    assert confidence_drop(-3.0, -1.0) == 0.0
    assert confidence_drop(-1.0, -1.0) == 0.0


def test_confidence_drop_zero_when_logprob_missing():
    assert confidence_drop(None, -1.0) == 0.0
    assert confidence_drop(-1.0, None) == 0.0
    assert confidence_drop(None, None) == 0.0
