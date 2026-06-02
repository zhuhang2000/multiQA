"""模型抽象层。

本模块隐藏具体推理后端（transformers / vLLM / 远程 API 等）。上层代码
只依赖 `BaseVLMScorer` 接口，绝不直接 import transformers 或 vLLM，
从而保证后端可替换、可测试。

第一版提供：
    - MockVLMScorer：纯规则实现，用于测试与跑通流程。
    - QwenVLScorer：真实 Qwen-VL 后端的占位实现，仅保留接口与 TODO。
"""

from __future__ import annotations

from typing import Optional

from .schema import ModelAnswer


class BaseVLMScorer:
    """视觉语言模型打分器的抽象接口。

    任何具体后端都应继承本类并实现 `answer` 与 `reconstruct_question`。
    上层（scorer.py）只面向本接口编程。
    """

    def answer(
        self,
        image: Optional[str],
        text: Optional[str],
        question: str,
        n_samples: int = 1,
        temperature: float = 0.0,
    ) -> list[ModelAnswer]:
        """对给定输入回答问题。

        Args:
            image: 图片路径，None 表示遮图 / 无图。
            text: 上下文文本，None 表示遮文 / 无文。
            question: 问题文本。
            n_samples: 采样数量；>1 时用于稳定性评估。
            temperature: 采样温度，0 表示贪心。

        Returns:
            长度为 `n_samples` 的 ModelAnswer 列表。
        """
        raise NotImplementedError

    def reconstruct_question(
        self,
        image: Optional[str],
        text: Optional[str],
        answer: str,
    ) -> str:
        """由 (输入 + 答案) 反推一个最可能的问题。

        用于评估问题可重建性 s_recon。

        Args:
            image: 图片路径，可能为 None。
            text: 上下文文本，可能为 None。
            answer: 候选答案文本。

        Returns:
            重建出的问题文本。
        """
        raise NotImplementedError


class MockVLMScorer(BaseVLMScorer):
    """用于测试的 mock 模型，不调用任何真实推理后端。

    采用确定性的简单规则，使得流程可跑通、行为可预测：
        - answer：根据当前可用的模态拼接一个伪答案，遮掉模态会改变输出，
          因此 s_vis / s_txt 能产生非零信号。
        - reconstruct_question：基于答案构造一个伪问题。
    """

    def __init__(self, seed: int = 0) -> None:
        """初始化 mock 模型。

        Args:
            seed: 预留的随机种子（当前确定性实现未使用，保留以兼容接口）。
        """
        self.seed = seed

    def answer(
        self,
        image: Optional[str],
        text: Optional[str],
        question: str,
        n_samples: int = 1,
        temperature: float = 0.0,
    ) -> list[ModelAnswer]:
        """根据可用模态确定性地生成伪答案。"""
        parts: list[str] = []
        if image is not None:
            parts.append("img")
        if text is not None:
            # 取文本前若干词，模拟“答案受文本影响”。
            head = " ".join(text.split()[:3])
            parts.append(f"txt:{head}")
        parts.append(f"q:{' '.join(question.split()[:3])}")

        base = " ".join(parts) if parts else "empty"
        # 温度 > 0 时在尾部附加样本编号，制造轻微差异，便于稳定性测试。
        answers: list[ModelAnswer] = []
        for i in range(max(1, n_samples)):
            text_out = base if temperature == 0.0 else f"{base} #{i}"
            answers.append(ModelAnswer(answer=text_out, logprob=-1.0 * len(text_out)))
        return answers

    def reconstruct_question(
        self,
        image: Optional[str],
        text: Optional[str],
        answer: str,
    ) -> str:
        """由答案构造一个确定性伪问题。"""
        return f"what is {answer}"


class QwenVLScorer(BaseVLMScorer):
    """Qwen-VL-7B 真实后端的占位实现（第一版不真正加载大模型）。

    保留 `model_path` / `backend` / `device` 等参数，便于后续接入
    transformers 或 vLLM。当前仅定义接口并抛出 NotImplementedError。
    """

    def __init__(
        self,
        model_path: str,
        backend: str = "transformers",
        device: str = "cuda",
        **kwargs: object,
    ) -> None:
        """记录后端配置，但不进行实际加载。

        Args:
            model_path: 模型权重路径或 HuggingFace repo id。
            backend: 推理后端，例如 "transformers" 或 "vllm"。
            device: 设备标识，例如 "cuda" / "cpu"。
            **kwargs: 透传给后端的其它配置（如 dtype、max_tokens）。
        """
        self.model_path = model_path
        self.backend = backend
        self.device = device
        self.kwargs = dict(kwargs)
        self._engine = None  # TODO: 延迟加载真实推理引擎。

    def _ensure_loaded(self) -> None:
        """延迟加载推理引擎。

        TODO:
            - backend == "transformers": 加载 Qwen-VL processor 与 model。
            - backend == "vllm": 初始化 vLLM 引擎并配置多模态输入。
        """
        raise NotImplementedError(
            "QwenVLScorer 尚未实现真实后端加载；第一版请使用 MockVLMScorer。"
        )

    def answer(
        self,
        image: Optional[str],
        text: Optional[str],
        question: str,
        n_samples: int = 1,
        temperature: float = 0.0,
    ) -> list[ModelAnswer]:
        # TODO: 构造多模态 prompt -> 调用后端采样 -> 封装为 ModelAnswer。
        raise NotImplementedError(
            "QwenVLScorer.answer 尚未实现；第一版请使用 MockVLMScorer。"
        )

    def reconstruct_question(
        self,
        image: Optional[str],
        text: Optional[str],
        answer: str,
    ) -> str:
        # TODO: 构造“给定答案反推问题”的 prompt 并调用后端。
        raise NotImplementedError(
            "QwenVLScorer.reconstruct_question 尚未实现；第一版请使用 MockVLMScorer。"
        )
