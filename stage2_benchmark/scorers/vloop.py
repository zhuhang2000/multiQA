"""V-Loop baseline scorer（简化 training-free 版）。

核心思路：从 (question, answer) 构造验证问题，用原图文回答，比较一致性。
第一版对 choice / numeric / blank 构造确定性验证问题；开放题走 fallback。
"""

from __future__ import annotations

from .base import Scorer, ScoreResult
from ..eval_set import EvalItem


class VLoopScorer(Scorer):
    """Simplified V-Loop：构造验证问题 → 回答 → 与期望比较。"""

    name = "vloop"

    def __init__(self, vlm, semantic_evaluator=None) -> None:
        """
        Args:
            vlm: BaseVLMScorer 实例。
            semantic_evaluator: 预留接口，可接入 embedding 相似度（暂未使用）。
        """
        self._vlm = vlm
        self._semantic_evaluator = semantic_evaluator

    def _make_verification(self, item: EvalItem) -> tuple[str, str]:
        """构造验证问题和期望答案。

        Returns:
            (verification_question, expected_answer)。无法构造时返回 ("", "")。
        """
        qtype = (item.qtype or "").strip().lower()
        if qtype == "choice":
            vq = (
                f"Given the context, is the answer to '{item.question}' "
                f"equal to '{item.answer}'? Reply yes or no."
            )
            return vq, "yes"
        if qtype == "numeric":
            vq = f"What is the numerical value for: {item.question}"
            return vq, item.answer
        if qtype == "blank":
            vq = f"Complete the answer: {item.question}"
            return vq, item.answer
        # open question —— fallback
        return "", ""

    def score(self, item: EvalItem) -> ScoreResult:
        from qa_quality_scorer.compare import answer_distance

        vq, expected = self._make_verification(item)
        if not vq:
            return ScoreResult(
                item_id=item.id,
                scorer_name=self.name,
                score=0.5,
                raw={"mode": "fallback", "reason": "open question, no verification implemented"},
            )

        v_ans = self._vlm.answer(
            image=item.image_path,
            text=item.text,
            question=vq,
        )[0].answer
        sim = 1.0 - answer_distance(v_ans, expected)

        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=sim,
            raw={
                "mode": "verification",
                "verification_question": vq,
                "expected": expected,
                "verification_answer": v_ans,
                "similarity": sim,
            },
        )
