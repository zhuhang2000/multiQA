# qa_quality_scorer — 多模态 QA 质量打分（第一阶段骨架）

对候选的 **图片 + 文本 + 问题 + 答案** 数据进行**四维质量打分**，用于筛选
高价值、正确且 grounded 的 QA 对。

本仓库是第一阶段的**工程骨架**：接口稳定、模块清晰、可用 mock 模型直接跑通，
方便后续替换为真实的 Qwen-VL-7B / vLLM 后端。

## 四个分数的含义

所有分数归一化到 `[0, 1]`。

| 字段       | 含义           | 直觉                                                    |
| ---------- | -------------- | ------------------------------------------------------- |
| `s_vis`    | 视觉依赖度     | 遮掉图片后回答变化越大 → 越说明该 QA 真正依赖图像        |
| `s_txt`    | 文本依赖度     | 遮掉文本后回答变化越大 → 越说明该 QA 真正依赖上下文文本  |
| `s_stab`   | 语义稳定性     | 在语义保持扰动下回答越一致 → 越稳定可靠                  |
| `s_recon`  | 问题可重建性   | 由 (输入 + 答案) 能反推出原问题 → 答案与问题越自洽       |

> 注意：`s_vis / s_txt / s_stab` 比较的是模型在**完整输入下的回答 `base_ans`**，
> 而不是直接比较候选标准答案。候选答案主要用于 `reconstruct_question()` 计算 `s_recon`。

## 项目结构

```text
qa_quality_scorer/
  schema.py      # 数据结构（QAItem / ModelAnswer / ScoreVector）—— 底座
  model.py       # 模型抽象层，隐藏推理后端（Mock / Qwen 占位）—— 底座
  perturb.py     # 消融与语义保持扰动 —— 底座
  compare.py     # 文本相似度 / 距离（exact、token F1）—— 底座
  scorer.py      # 四维打分器（组合底座）—— 上层
  calibrate.py   # 逻辑回归校准器（四维 → 概率）—— 上层
  io_utils.py    # JSONL 读写
  cli_score.py   # 命令行入口
tests/           # 最小测试
```

设计原则：底座稳定，上层只依赖底座、不反向污染底座；上层代码不直接 import
`transformers` / `vLLM`，只面向 `BaseVLMScorer` 接口编程。

## 安装

第一版用 mock 跑通**只需 Python 3.9+ 标准库**。可选依赖：

```bash
pip install -r requirements.txt
```

（`scikit-learn` / `numpy` 仅校准器需要；`pytest` 仅测试需要。）

## 运行 mock 打分

```bash
python -m qa_quality_scorer.cli_score \
  --input data/sample.jsonl \
  --output outputs/scores.jsonl \
  --model-backend mock
```

参数：

- `--input`：输入 JSONL。
- `--output`：输出 JSONL（包含原始字段 + 四维分数）。
- `--model-backend`：`mock`（默认）或 `qwen`。
- `--model-path`：`qwen` 后端必需。
- `--perturb-k`：语义保持扰动数量，默认 `3`。
- `--compare-mode`：`token_f1`（默认）或 `exact`。

### 输入格式（每行一条 JSON）

```json
{"id": "001", "image_path": "path/to/image.png", "text": "context text", "question": "question", "answer": "answer", "qtype": "open"}
```

`image_path` / `text` 可为 `null`。输出在原始字段基础上追加
`s_vis` / `s_txt` / `s_stab` / `s_recon`。

## 运行测试

```bash
pytest -q
```

## 后续接入真实 Qwen-VL-7B

1. 在 `model.py` 的 `QwenVLScorer` 中实现 `_ensure_loaded()`：
   - `backend="transformers"`：加载 Qwen-VL processor 与 model；
   - `backend="vllm"`：初始化 vLLM 引擎并配置多模态输入。
2. 实现 `answer()`（构造多模态 prompt → 采样 → 封装 `ModelAnswer`）与
   `reconstruct_question()`（"给定答案反推问题" 的 prompt）。
3. CLI 用 `--model-backend qwen --model-path <repo_or_path>` 切换，
   **上层 scorer / compare / perturb 无需任何改动**。
4. 可在 `compare.py` 中加入 embedding 相似度以替换/补充 token F1，
   接口（`answer_distance` / `question_distance`）保持不变。
