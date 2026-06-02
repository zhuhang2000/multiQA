"""测试 scorers/base.py：ScoreResult clamp + MockScorer 基本行为。"""

from __future__ import annotations

import math

import pytest

from stage2_benchmark.eval_set import EvalItem
from stage2_benchmark.scorers.base import MockScorer, ScoreResult


def _item(id: str = "x") -> EvalItem:
    return EvalItem(
        id=id, image_path=None, text="ctx", question="q?",
        answer="A", reference_answer="A", qtype="choice",
        label=1, source="rule",
    )


class TestScoreResultClamp:
    def test_clamp_over_one(self):
        r = ScoreResult(item_id="x", scorer_name="t", score=2.5)
        assert r.score == pytest.approx(1.0)

    def test_clamp_under_zero(self):
        r = ScoreResult(item_id="x", scorer_name="t", score=-0.3)
        assert r.score == pytest.approx(0.0)

    def test_valid_passes_through(self):
        r = ScoreResult(item_id="x", scorer_name="t", score=0.42)
        assert r.score == pytest.approx(0.42)

    def test_raw_default_empty(self):
        r = ScoreResult(item_id="x", scorer_name="t", score=0.5)
        assert r.raw == {}

    def test_nan_raises(self):
        # NaN 不能被静默 clamp 成 1.0，必须抛错。
        with pytest.raises(ValueError):
            ScoreResult(item_id="x", scorer_name="t", score=math.nan)

    def test_inf_raises(self):
        with pytest.raises(ValueError):
            ScoreResult(item_id="x", scorer_name="t", score=math.inf)


class TestMockScorer:
    def test_returns_score_result(self):
        scorer = MockScorer(fixed_score=0.6)
        result = scorer.score(_item())
        assert isinstance(result, ScoreResult)

    def test_score_in_range(self):
        for s in (0.0, 0.5, 1.0):
            r = MockScorer(fixed_score=s).score(_item())
            assert 0.0 <= r.score <= 1.0

    def test_fixed_score_reflected(self):
        r = MockScorer(fixed_score=0.65).score(_item())
        assert r.score == pytest.approx(0.65)

    def test_item_id_preserved(self):
        r = MockScorer().score(_item(id="abc"))
        assert r.item_id == "abc"

    def test_scorer_name(self):
        assert MockScorer.name == "mock"
        assert MockScorer().score(_item()).scorer_name == "mock"
