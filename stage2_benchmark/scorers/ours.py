"""Milestone 2：包装第一阶段成果，作为 ours_calibrated scorer。

运行时才 import qa_quality_scorer，避免模块级导入失败影响其余 scorer。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Scorer, ScoreResult
from ..eval_set import EvalItem

if TYPE_CHECKING:
    from qa_quality_scorer.scorer import FourComponentScorer
    from qa_quality_scorer.calibrate import LogisticCalibrator


class OursCalibratedScorer(Scorer):
    """将第一阶段 FourComponentScorer + LogisticCalibrator 封装为统一 Scorer。

    流程：EvalItem → QAItem → ScoreVector → calibrated_prob → ScoreResult。
    raw 中保存四维分量，方便 error analysis。
    """

    name = "ours_calibrated"

    def __init__(
        self,
        four_component_scorer: "FourComponentScorer",
        calibrator: "LogisticCalibrator",
    ) -> None:
        self._scorer = four_component_scorer
        self._calibrator = calibrator

    def score(self, item: EvalItem) -> ScoreResult:
        # 运行时 import，避免模块级依赖 qa_quality_scorer。
        from qa_quality_scorer.schema import QAItem

        qa_item = QAItem(
            id=item.id,
            image_path=item.image_path,
            text=item.text,
            question=item.question,
            answer=item.answer,
            qtype=item.qtype,
            meta=dict(item.meta),
        )
        sv = self._scorer.score(qa_item)
        prob = self._calibrator.predict_proba(sv)

        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=prob,
            raw={
                "s_vis": sv.s_vis,
                "s_txt": sv.s_txt,
                "s_stab": sv.s_stab,
                "s_recon": sv.s_recon,
                "calibrated_prob": prob,
            },
        )
