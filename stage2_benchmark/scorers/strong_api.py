"""Strong API scorer（强模型上界）。

这是第二阶段唯一允许调用外部 LLM/VLM API 的文件。
角色是"考生 / 上界参考"，绝不能进入 ground truth 逻辑。

API key / client 通过外部注入，不硬编码。
"""

from __future__ import annotations

import json as _json

from .base import Scorer, ScoreResult
from ..eval_set import EvalItem


class MockStrongAPIScorer(Scorer):
    """用于测试的 mock strong API scorer，不调用真实 API。"""

    name = "strong_api_mock"

    def __init__(self, fixed_score: float = 0.8) -> None:
        self.fixed_score = max(0.0, min(1.0, fixed_score))

    def score(self, item: EvalItem) -> ScoreResult:
        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=self.fixed_score,
            raw={"mode": "mock_api"},
        )


class StrongAPIScorer(Scorer):
    """强模型上界 scorer，接受任意符合简单接口的 API client。

    prompt 要求强模型判断：给定 (image/text/question/answer)，
    该 QA 是否正确且 grounded，输出 0~1 分数。

    client 接口约定（鸭子类型）：
        response = client.complete(model, prompt, image_path=None)
        response.text -> str   # JSON {"score": float, "reasoning": str}

    TODO:
        - 适配 OpenAI client（openai.ChatCompletion）。
        - 适配 Anthropic client（anthropic.Anthropic().messages.create）。
        - 适配 Google Gemini client。
        调用方在外部初始化 client，注入到 StrongAPIScorer，此处不 import 任何 SDK。
    """

    name = "strong_api"

    def __init__(self, client, model_name: str) -> None:
        self._client = client
        self._model_name = model_name

    @staticmethod
    def _build_prompt(item: EvalItem) -> str:
        parts: list[str] = []
        if item.text:
            parts.append(f"Context: {item.text}")
        parts.append(f"Question: {item.question}")
        parts.append(f"Candidate answer: {item.answer}")
        parts.append(
            'Is this answer correct and grounded in the provided context/image? '
            'Reply with JSON: {"score": <float 0-1>, "reasoning": "<brief>"}'
        )
        return "\n".join(parts)

    def score(self, item: EvalItem) -> ScoreResult:
        prompt = self._build_prompt(item)
        response = self._client.complete(
            model=self._model_name,
            prompt=prompt,
            image_path=item.image_path,
        )
        raw_text = getattr(response, "text", str(response))
        try:
            parsed = _json.loads(raw_text)
            raw_score = float(parsed.get("score", 0.5))
        except Exception:
            raw_score = 0.5

        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=raw_score,
            raw={"model": self._model_name, "response": raw_text},
        )
