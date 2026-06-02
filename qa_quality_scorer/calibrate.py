"""分数校准器。

把四维 ScoreVector 映射为一个 [0, 1] 的总体质量概率。第一版使用
逻辑回归（sklearn）。sklearn 不可用时给出清晰报错。
"""

from __future__ import annotations

import json
from typing import Optional

from .schema import ScoreVector

_SKLEARN_IMPORT_ERROR = (
    "LogisticCalibrator 需要 scikit-learn。请先安装：pip install scikit-learn"
)


def _require_sklearn():
    """导入 sklearn 的 LogisticRegression，缺失时抛出清晰错误。"""
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(_SKLEARN_IMPORT_ERROR) from exc
    return LogisticRegression


class LogisticCalibrator:
    """基于逻辑回归的四维分数校准器。

    将 ScoreVector.to_list() 作为特征，二分类标签（1=高质量，0=低质量）
    作为目标，输出质量概率。
    """

    def __init__(self) -> None:
        """初始化空校准器（尚未 fit）。"""
        self._model: Optional[object] = None

    def fit(self, score_vectors: list[ScoreVector], labels: list[int]) -> None:
        """拟合校准器。

        Args:
            score_vectors: 训练样本的四维分数。
            labels: 对应的二分类标签（0 / 1）。

        Raises:
            ValueError: 输入为空或长度不一致。
            ImportError: sklearn 不可用。
        """
        if len(score_vectors) != len(labels):
            raise ValueError("score_vectors 与 labels 长度必须一致。")
        if not score_vectors:
            raise ValueError("训练数据不能为空。")

        LogisticRegression = _require_sklearn()
        x = [sv.to_list() for sv in score_vectors]
        model = LogisticRegression()
        model.fit(x, labels)
        self._model = model

    def predict_proba(self, score_vector: ScoreVector) -> float:
        """预测单个样本为正类（高质量）的概率。

        Args:
            score_vector: 四维分数。

        Returns:
            正类概率，范围 [0, 1]。

        Raises:
            RuntimeError: 尚未 fit 或加载模型。
        """
        if self._model is None:
            raise RuntimeError("校准器尚未拟合，请先调用 fit() 或 load()。")
        proba = self._model.predict_proba([score_vector.to_list()])[0]
        # 取正类（label==1）的概率；classes_ 已排序。
        classes = list(self._model.classes_)
        if 1 in classes:
            return float(proba[classes.index(1)])
        # 若训练标签里没有正类，退化为最后一类的概率。
        return float(proba[-1])

    def save(self, path: str) -> None:
        """把已拟合的模型参数保存为 JSON。

        仅保存逻辑回归的系数、截距与类别，便于无 joblib 依赖地复现。

        Raises:
            RuntimeError: 尚未 fit。
        """
        if self._model is None:
            raise RuntimeError("没有可保存的已拟合模型。")
        payload = {
            "coef": self._model.coef_.tolist(),
            "intercept": self._model.intercept_.tolist(),
            "classes": [int(c) for c in self._model.classes_],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "LogisticCalibrator":
        """从 JSON 重建校准器。

        Args:
            path: save() 写出的 JSON 路径。

        Returns:
            可直接 predict_proba 的 LogisticCalibrator。

        Raises:
            ImportError: sklearn 不可用。
        """
        LogisticRegression = _require_sklearn()
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        import numpy as np

        model = LogisticRegression()
        model.coef_ = np.array(payload["coef"], dtype=float)
        model.intercept_ = np.array(payload["intercept"], dtype=float)
        model.classes_ = np.array(payload["classes"])
        # 标记为已拟合所需的最少属性。
        model.n_features_in_ = model.coef_.shape[1]

        inst = cls()
        inst._model = model
        return inst
