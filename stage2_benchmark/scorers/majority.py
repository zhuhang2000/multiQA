"""Majority vote baseline scorer。

对同一 QA 采样 n 次回答，统计与候选答案一致的比例作为分数。
"""

from __future__ import annotations

from .base import Scorer, ScoreResult
from ..eval_set import EvalItem


class MajorityVoteScorer(Scorer):
    """多数投票：采样 n 次，取与 item.answer 的平均相似度作为分数。"""

    name = "majority_vote"

    def __init__(
        self,
        vlm,
        n_samples: int = 5,
        temperature: float = 0.7,
        compare_mode: str = "token_f1",
    ) -> None:
        self._vlm = vlm
        self._n = n_samples
        self._temperature = temperature
        self._compare_mode = compare_mode

    def score(self, item: EvalItem) -> ScoreResult:
        from qa_quality_scorer.compare import answer_distance

        answers = self._vlm.answer(
            image=item.image_path,
            text=item.text,
            question=item.question,
            n_samples=self._n,
            temperature=self._temperature,
        )
        sampled = [a.answer for a in answers]
        # 一致性 = 1 - distance（越近越一致）。
        agreements = [
            1.0 - answer_distance(s, item.answer, mode=self._compare_mode)
            for s in sampled
        ]
        score = sum(agreements) / len(agreements) if agreements else 0.0

        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=score,
            raw={
                "sampled_answers": sampled,
                "agreements": agreements,
                "n_samples": self._n,
                "temperature": self._temperature,
            },
        )
