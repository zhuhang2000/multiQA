"""RC² / cycle consistency baseline scorer。

核心思想：给定 (图文 + 答案)，反推问题；反推问题与原问题越相似，分数越高。
第一版不要求完美复现论文，先实现 cycle consistency 的核心逻辑。
"""

from __future__ import annotations

from .base import Scorer, ScoreResult
from ..eval_set import EvalItem


class RC2CycleScorer(Scorer):
    """Cycle consistency scorer：answer → reconstruct_question → similarity。

    复用第一阶段 BaseVLMScorer.reconstruct_question() 接口。
    """

    name = "rc2_cycle"

    def __init__(self, vlm, compare_mode: str = "token_f1") -> None:
        """
        Args:
            vlm: 实现了 BaseVLMScorer 接口的模型（含 reconstruct_question）。
            compare_mode: 文本比较模式，"token_f1" 或 "exact"。
        """
        self._vlm = vlm
        self._compare_mode = compare_mode

    def score(self, item: EvalItem) -> ScoreResult:
        from qa_quality_scorer.compare import question_distance

        recon_q = self._vlm.reconstruct_question(
            image=item.image_path,
            text=item.text,
            answer=item.answer,
        )
        sim = 1.0 - question_distance(item.question, recon_q, mode=self._compare_mode)

        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=sim,
            raw={
                "reconstructed_question": recon_q,
                "question_similarity": sim,
                "compare_mode": self._compare_mode,
            },
        )
