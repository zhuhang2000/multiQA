# stage3_eval —— 第三阶段下游对照实验

在单卡 A100、Qwen-VL-7B + LoRA 的设定下做一组严格对照，验证「用我们的秤（第一阶段
校准分）筛出的数据」是否真的训得更好。三组串行跑，不并行。

## 两条铁律（实现已结构化保证，不靠人记得）

1. **三组对照的唯一变量是数据来源**，所有训练超参由 `configs/base_train.yaml`
   单点控制、强制一致。`config.py` 在加载时校验：任一组配置里出现训练超参或未知键
   都会直接报错；起训前 `assert_groups_identical` 再断言一次。组内只允许
   `method / dataset / note`。

2. **先用几百条小数据把整条链路跑通**（`train_backend: mock`，无 GPU）：确认不 OOM、
   能出分、能出汇总表，再上正式的 1~3 万条 + 真实后端。这与前两阶段「先小规模验证再
   放大」是同一原则。

## 模块

| 文件 | 职责 | 单卡注意 |
|------|------|----------|
| `config.py` | 配置护城河：单点控制超参，禁止各组改超参 | 实验成立的根 |
| `filter.py` | 用 random/ours/strong_api 各筛一份**等量**数据 | strong_api 按 QA hash 结果缓存 |
| `prepare_data.py` | QAItem → LLaMA-Factory sharegpt/mllm（或 swift）格式 | 图像占位符数量与 images 一致 |
| `train_lora.py` | 调成熟后端串行跑三组，不自己写 trainer | 训完 `empty_cache` + `.done` 断点续跑 |
| `eval_down.py` | benchmark 跑分（**题型分层**）+ 污染检查 | 推理建议 vLLM 加载 adapter |
| `collapse_mon.py` | 视觉依赖监控，**直接复用第一阶段 S_vis** | 三组用同一固定探针集 |
| `run_all.py` | 串行编排 + 日志 + 断点续跑 | 全流程可能跑一两天 |

落地优先级：`base_train.yaml + train_lora`（先跑通一组）→ `filter + prepare`
→ `eval_down`（vLLM 推理）→ `collapse_mon`（复用第一阶段）→ `run_all`（串起来）。

## 快速跑通（mock，无 GPU）

```bash
# 在仓库根目录执行；experiment.yaml 内的相对路径相对 --root 解析（默认=当前工作目录）。
python -m stage3_eval.run_all --config stage3_eval/configs/experiment.yaml
# 也可显式指定根目录与 benchmark 目录：
python -m stage3_eval.run_all --config <某处>/experiment.yaml --root <数据根> --benchmarks-dir <某处>
```

**路径解析规则（明确、可预期）**：`experiment.yaml` 内的相对路径
（`candidate_pool` / `probe_set` / `output_root`）一律相对 `--root` 解析，benchmark
默认在 `<root>/data/benchmarks`（可用 `--benchmarks-dir` 覆盖）。绝对路径原样使用。
preflight 校验先于任何输出/日志创建——缺数据时连 `output_root` 都不会被建出来。

需要在 `<root>/data/` 下提供：`stage3_candidates.jsonl`（候选池，`ours` 需每条 meta 带
`calibrated_score`）、`stage3_probe.jsonl`（固定探针集）、`data/benchmarks/{name}.jsonl`
（每行含 `id/question/gt/qtype`）。**这些文件由 `validate_inputs` 在 filter/train 之前
统一校验**：任一缺失或为空直接 `ValueError`，绝不带病跑训练，也绝不把「没跑评测」
伪装成「得 0 分」（summary 对未执行的评测写 `NA` 而非 `0.0`）。

产物落在 `stage3_eval/results/`：每组的 `filtered_*.jsonl`、`train_*.json`、adapter、
`eval.json`、`collapse.json`，以及总 `summary.csv`。

## 切到正式实验

1. `experiment.yaml`：`n_target` 改 10000~30000，`train_backend` 改 `llamafactory`
   或 `swift`。
2. 真实推理/探针：`run_all.run_experiment` 注入 `runner=VLLMInferenceRunner(...)` 与
   `probe_model_factory=load_with_adapter(...)`（见 `eval_down.py` / `collapse_mon.py`
   的 TODO 占位）。
3. strong_api：注入真实质量判定 `quality_fn`（第三阶段唯一允许碰 API 的地方），缓存
   自动按 QA hash 落盘到 `results/strong_api_cache.jsonl`。
