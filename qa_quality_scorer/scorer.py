"""四维质量打分器。

组合 model / perturb / compare 底座，对单条 QAItem 产出 ScoreVector。
本模块属于上层逻辑，只依赖底座接口，不被底座反向依赖。
"""

from __future__ import annotations

from .compare import answer_distance, question_distance
from .model import BaseVLMScorer
from .perturb import ablate_image, ablate_text, semantic_preserving
from .schema import QAItem, ScoreVector


def _clamp01(x: float) -> float:
    """把数值裁剪到 [0, 1]。"""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


class FourComponentScorer:
    """四维质量打分器。

    四个维度：
        s_vis   遮图后 base answer 的变化（视觉依赖度）。
        s_txt   遮文后 base answer 的变化（文本依赖度）。
        s_stab  语义保持扰动下回答的一致程度（稳定性）。
        s_recon 由 (输入 + 候选答案) 反推问题与原问题的相似度。

    注意：s_vis / s_txt / s_stab 比较的都是模型在完整输入下的回答
    base_ans，而非候选标准答案。候选答案主要用于 reconstruct_question。
    """

    def __init__(
        self,
        vlm: BaseVLMScorer,
        perturb_k: int = 3,
        compare_mode: str = "token_f1",
    ) -> None:
        """初始化打分器。

        Args:
            vlm: 已实例化的模型后端（实现 BaseVLMScorer）。
            perturb_k: 语义保持扰动的数量。
            compare_mode: 文本比较模式，"token_f1" 或 "exact"。
        """
        self.vlm = vlm
        self.perturb_k = perturb_k
        self.compare_mode = compare_mode

    def score(self, item: QAItem) -> ScoreVector:
        """对单条样本计算四维分数。

        Args:
            item: 候选 QA 样本。

        Returns:
            裁剪到 [0, 1] 的 ScoreVector。
        """
        # 1) 完整输入下的 base answer。
        base_ans = self.vlm.answer(
            image=item.image_path,
            text=item.text,
            question=item.question,
        )[0].answer

        # 2) 遮图后的回答 -> 视觉依赖度。
        no_img_ans = self.vlm.answer(
            image=ablate_image(item),
            text=item.text,
            question=item.question,
        )[0].answer
        s_vis = answer_distance(base_ans, no_img_ans, mode=self.compare_mode)

        # 3) 遮文后的回答 -> 文本依赖度。
        no_txt_ans = self.vlm.answer(
            image=item.image_path,
            text=ablate_text(item),
            question=item.question,
        )[0].answer
        s_txt = answer_distance(base_ans, no_txt_ans, mode=self.compare_mode)

        # 4) 语义保持扰动 -> 稳定性。
        variants = semantic_preserving(item, k=self.perturb_k)
        distances: list[float] = []
        for img_v, txt_v in variants:
            pert_ans = self.vlm.answer(
                image=img_v,
                text=txt_v,
                question=item.question,
            )[0].answer
            distances.append(answer_distance(base_ans, pert_ans, mode=self.compare_mode))
        avg_distance = sum(distances) / len(distances) if distances else 0.0
        s_stab = 1.0 - avg_distance

        # 5) 问题重建 -> 可重建性。
        recon_q = self.vlm.reconstruct_question(
            image=item.image_path,
            text=item.text,
            answer=item.answer,
        )
        s_recon = 1.0 - question_distance(
            item.question, recon_q, mode=self.compare_mode
        )

        # 6) 统一裁剪到 [0, 1]。
        return ScoreVector(
            s_vis=_clamp01(s_vis),
            s_txt=_clamp01(s_txt),
            s_stab=_clamp01(s_stab),
            s_recon=_clamp01(s_recon),
        )
