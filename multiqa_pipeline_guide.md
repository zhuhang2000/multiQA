# multiQA 整体调用流程说明

本文档按当前仓库代码状态梳理第一、第二、第三阶段的调用顺序、输入数据、输出目录、缺失数据和下游用途。当前仓库已经可以用 mock 数据跑通第一、第二阶段的流程测试，但真实打分和真实实验仍需要补齐数据、图片和模型/API 后端。

## 0. 当前可用数据与主要缺口

当前 `data/` 目录已有：

- `data/sample.jsonl`：第一阶段 `QAItem` 样例数据，可用于 `qa_quality_scorer.cli_score` 冒烟测试。
- `data/eval_set_labeled.template.jsonl`：第二阶段带 `label` 的 eval set 模板，可用于 `validate_eval_set` 和 `run_benchmark` 冒烟测试。
- `data/eval_set_labeled.template.README.md`：第二阶段 eval set 字段说明。

当前缺少或不完整：

- `data/images/*.png`：模板中的多模态样例引用了图片路径，但当前图片文件缺失。mock 流程可以跑，真实 VLM/API 打分前必须补齐图片，或把纯文本样本写成 `image_path: null`。
- `data/eval_set_labeled.jsonl`：正式第二阶段评估集。当前只有 `.template.jsonl`，不建议把模板直接当正式数据。
- 第一阶段正式候选池：需要包含 `id/image_path/text/question/answer/qtype/meta` 等字段的一批 QA 样本。
- 第一阶段校准训练数据：需要四维分数对应的人工或规则标签，用于训练 `LogisticCalibrator`。
- `data/stage3_candidates.jsonl`：第三阶段候选池，`ours` 筛选方法要求每条样本已有 `meta["calibrated_score"]`。
- `data/stage3_probe.jsonl`：第三阶段 collapse 视觉依赖监控探针集。
- `data/benchmarks/{sciqa,chartqa,mmbench}.jsonl`：第三阶段下游 benchmark 文件，名字来自 `stage3_eval/configs/experiment.yaml`。
- 真实模型后端：`QwenVLScorer`、`VLLMInferenceRunner`、`load_with_adapter` 目前都是占位；mock 只能验证流程。

## 1. 第一阶段：QA 四维质量打分

### 目标

第一阶段把每条候选 QA 样本打成四维分数：

- `s_vis`：遮图后答案变化程度，衡量视觉依赖。
- `s_txt`：遮文后答案变化程度，衡量文本依赖。
- `s_stab`：语义保持扰动下回答是否稳定。
- `s_recon`：由候选答案反推问题后，与原问题的相似程度。

核心入口是 `qa_quality_scorer/scorer.py` 的 `FourComponentScorer`。它会多次调用模型接口：

- `vlm.answer(...)`
- `vlm.reconstruct_question(...)`

因此正式结果必须使用真实 VLM 或多模态 API。当前 `MockVLMScorer` 只用于流程测试。

### 当前可运行命令

用当前样例数据跑 mock 流程：

```bash
python -m qa_quality_scorer.cli_score ^
  --input data/sample.jsonl ^
  --output outputs/stage1_scores.jsonl ^
  --model-backend mock
```

在 PowerShell 中也可以写成单行：

```bash
python -m qa_quality_scorer.cli_score --input data/sample.jsonl --output outputs/stage1_scores.jsonl --model-backend mock
```

### 输入数据

输入文件格式对应 `qa_quality_scorer/schema.py` 的 `QAItem`，每行 JSON 至少需要：

- `id`
- `question`
- `answer`

可选字段：

- `image_path`
- `text`
- `qtype`
- `meta`

当前样例：`data/sample.jsonl`。

### 输出结果

输出文件：`outputs/stage1_scores.jsonl`

每行包含原始 QA 字段，以及：

- `s_vis`
- `s_txt`
- `s_stab`
- `s_recon`

这些四维分数有两个下游用途：

- 训练/加载 `LogisticCalibrator` 后得到总体质量概率。
- 写回候选样本的 `meta["calibrated_score"]`，供第三阶段 `ours` 数据筛选使用。

### 当前缺口

- `--model-backend qwen` 会构造 `QwenVLScorer`，但真实加载和推理尚未实现。
- 真实数据中的 `image_path` 必须指向实际图片。
- 当前没有提供正式候选池和人工标注质量标签，因此只能得到 mock 四维分数，不能完成可信校准。

## 2. 第一阶段校准：四维分数到总体质量分

### 目标

`qa_quality_scorer/calibrate.py` 的 `LogisticCalibrator` 把 `[s_vis, s_txt, s_stab, s_recon]` 映射为一个 `[0, 1]` 的总体质量概率。

这个概率建议写回样本：

```json
{
  "meta": {
    "calibrated_score": 0.83
  }
}
```

### 输入数据

需要两类数据：

- 第一阶段输出的四维分数。
- 对应的二分类标签：`1` 表示高质量，`0` 表示低质量。

### 输出结果

建议输出：

- `outputs/calibrator.json`：`LogisticCalibrator.save(...)` 保存的校准器参数。
- `data/stage3_candidates.jsonl`：带 `meta["calibrated_score"]` 的候选池，给第三阶段使用。

### 当前缺口

仓库里有校准器实现，但没有单独的校准 CLI，也没有正式校准训练集。当前第二阶段的 `ours` 在未传 `--calibrator-path` 时会使用合成数据训练一个占位校准器，只能用于流程验证。

## 3. 第二阶段：Benchmark 评估 scorer 能力

### 目标

第二阶段不训练模型，而是用带 `label` 的 eval set 比较多个 scorer 的区分能力。核心问题是：哪种 scorer 更能区分高质量 QA 和低质量 QA。

入口脚本：

- `stage2_benchmark/validate_eval_set.py`
- `stage2_benchmark/run_benchmark.py`

### 第一步：校验 eval set

当前模板可直接校验：

```bash
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.template.jsonl
```

正式数据建议命名为：

```bash
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.jsonl
```

校验会检查：

- 是否有已标注样本。
- 是否同时包含正负例。
- `label` 是否合法。
- ID 是否重复。
- 图片路径是否缺失。
- 负例是否填写 `failure_type`。

### 第二步：运行 benchmark

当前 mock 流程：

```bash
python -m stage2_benchmark.run_benchmark ^
  --eval-set data/eval_set_labeled.template.jsonl ^
  --scorers mock ^
  --output-dir outputs/stage2_benchmark ^
  --cache-dir outputs/stage2_cache
```

正式评测时可使用：

```bash
python -m stage2_benchmark.run_benchmark ^
  --eval-set data/eval_set_labeled.jsonl ^
  --scorers ours,rc2,majority,vloop ^
  --output-dir outputs/stage2_benchmark ^
  --cache-dir outputs/stage2_cache ^
  --calibrator-path outputs/calibrator.json
```

### 输入数据

第二阶段 eval set 每行至少需要：

- `id`
- `image_path`
- `text`
- `question`
- `answer`
- `reference_answer`
- `qtype`
- `label`

建议补充：

- `source`
- `split`
- `tags`
- `failure_type`
- `meta`

`label` 的含义：

- `1`：答案正确且 grounded。
- `0`：答案错误，或虽然答案正确但不 grounded，例如文本泄露、图文冲突。

### 输出结果

默认输出根目录：`outputs/stage2_benchmark/`

主要产物：

- `outputs/stage2_benchmark/scores/{scorer}.jsonl`：每条样本的 scorer 分数。
- `outputs/stage2_benchmark/metrics/main_table.csv`：主对比表，包含 ROC-AUC、PR-AUC、ECE 等。
- `outputs/stage2_benchmark/metrics/calibration_{scorer}.json`：校准曲线数据。
- `outputs/stage2_benchmark/figures/reliability_{scorer}.png`：如果安装了 matplotlib，会输出可靠性曲线图。

缓存目录：

- `outputs/stage2_cache/{scorer}.jsonl`

### 第二阶段结果给下一步什么用

第二阶段的结果主要用于回答：

- 当前第一阶段设计出来的 `ours` scorer 是否比 baseline 更会识别坏 QA。
- `s_vis/s_txt/s_stab/s_recon` 加校准后的总体分是否适合用作数据筛选依据。
- 哪些样本类型是 scorer 的弱点，比如 `text_only_leak`、`image_text_conflict`、`ocr_error`、`table_numeric`。

如果 `ours` 在第二阶段表现可靠，下一步才适合把它用于第三阶段数据筛选，即生成带 `calibrated_score` 的 `data/stage3_candidates.jsonl`。

### 当前缺口

- 当前只有模板 `data/eval_set_labeled.template.jsonl`，还缺正式 `data/eval_set_labeled.jsonl`。
- 模板中多条样本的图片路径缺失，真实评测前需要补齐。
- `run_benchmark.py` 当前 factory 支持 `mock/ours/rc2/majority/vloop`。`stage2_benchmark/scorers/strong_api.py` 已有实现骨架，但还没有接入当前 CLI factory。
- `ours/rc2/majority/vloop` 当前在 factory 中使用 `_make_mock_vlm()`，正式评测前需要改成真实 VLM/API 后端，否则只能得到流程结果。

## 4. 第三阶段：用筛出的数据做下游训练对照

### 目标

第三阶段验证第一阶段的“秤”是否真的能筛出更有价值的数据。它会构造三组等量数据：

- `random`：随机筛选，下界。
- `ours`：按第一阶段 `calibrated_score` 排序筛选，主角。
- `strong_api`：强模型/API 判质量后筛选，上界。

然后三组用完全相同训练超参进行 LoRA 训练，并在 benchmark 上评估。

总入口：

```bash
python -m stage3_eval.run_all --config stage3_eval/configs/experiment.yaml
```

### 当前配置

`stage3_eval/configs/experiment.yaml` 当前配置：

- `candidate_pool: data/stage3_candidates.jsonl`
- `n_target: 300`
- `train_backend: mock`
- `output_root: stage3_eval/results`
- `benchmarks: sciqa, chartqa, mmbench`
- `probe_set: data/stage3_probe.jsonl`

训练超参集中在：

- `stage3_eval/configs/base_train.yaml`

### 当前为什么还不能直接跑第三阶段

`run_all.py` 会在创建输出目录前做 preflight。当前缺少：

- `data/stage3_candidates.jsonl`
- `data/stage3_probe.jsonl`
- `data/benchmarks/sciqa.jsonl`
- `data/benchmarks/chartqa.jsonl`
- `data/benchmarks/mmbench.jsonl`

所以第三阶段现在不是模型问题，而是输入数据还没补齐。

### 第三阶段输入数据

`data/stage3_candidates.jsonl`：

- 格式复用第一阶段 `QAItem`。
- `random` 只需要普通 QA 字段。
- `ours` 必须有 `meta["calibrated_score"]`。
- `strong_api` 需要注入真实 `quality_fn`，或 mock 后端下使用 hash 假分数。

`data/stage3_probe.jsonl`：

- 固定探针集。
- 用于 collapse 视觉依赖监控。
- 三组必须共用同一份。

`data/benchmarks/{name}.jsonl`：

- 每行至少包含 `id/question/gt`。
- 可选 `image_path/text/qtype/meta`。

### 第三阶段输出结果

默认输出根目录：`stage3_eval/results/`

每组会产生：

- `filtered_{method}.jsonl`：筛出的等量训练样本。
- `train_{method}.json`：转换后的 LLaMA-Factory 或 swift 训练格式。
- adapter 目录或 mock adapter。
- `.done`：断点续跑标记。
- `eval.json`：benchmark 分层评估结果。
- `collapse.json`：视觉依赖监控结果。

总结果：

- `stage3_eval/results/summary.csv`
- `stage3_eval/results/summary.json`
- `stage3_eval/results/run_all.log`
- `stage3_eval/results/strong_api_cache.jsonl`

### 第三阶段结果用于什么

第三阶段最终用于回答：

- 用 `ours` 筛出来的数据训练后，是否比 `random` 更好。
- `ours` 与 `strong_api` 上界之间还有多少差距。
- 训练后的模型是否仍保持视觉依赖，而不是变成只靠文本捷径。
- 各 benchmark、各题型下是否有稳定收益。

## 5. 推荐的实际推进顺序

### Step 1：保持 mock，确认第一阶段 CLI 稳定

```bash
python -m qa_quality_scorer.cli_score --input data/sample.jsonl --output outputs/stage1_scores.jsonl --model-backend mock
```

预期结果：

- 生成 `outputs/stage1_scores.jsonl`。
- 每行有 `s_vis/s_txt/s_stab/s_recon`。

下一步用途：

- 验证 `QAItem -> ScoreVector -> JSONL` 链路。

### Step 2：补正式候选数据和图片

准备一个正式候选池，例如：

- `data/candidates.jsonl`
- `data/images/...`

预期结果：

- 每条样本都能被真实 VLM/API 读取。
- 缺图样本明确写 `image_path: null`。

下一步用途：

- 给第一阶段真实 scorer 打分。

### Step 3：接入真实 VLM/API 后端

实现或新增一个继承 `BaseVLMScorer` 的后端，至少支持：

- `answer(image, text, question, n_samples, temperature)`
- `reconstruct_question(image, text, answer)`

可选方案：

- 本地 transformers/vLLM 加载 Qwen-VL/Qwen2-VL。
- 远程多模态 API。

预期结果：

- 第一阶段输出真实四维分数。
- 第二阶段 `ours/rc2/majority/vloop` 不再使用 mock 模型。

下一步用途：

- 进入正式 scorer 评估和校准。

### Step 4：准备第二阶段正式 eval set

从模板复制并替换真实数据：

```text
data/eval_set_labeled.template.jsonl -> data/eval_set_labeled.jsonl
```

先校验：

```bash
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.jsonl
```

预期结果：

- 正负例都有。
- 标签合法。
- 图片路径存在。
- 关键负例覆盖文本泄露、图文冲突、答错、数值题等。

下一步用途：

- 用于第二阶段 benchmark。

### Step 5：运行第二阶段 benchmark

```bash
python -m stage2_benchmark.run_benchmark ^
  --eval-set data/eval_set_labeled.jsonl ^
  --scorers ours,rc2,majority,vloop ^
  --output-dir outputs/stage2_benchmark ^
  --cache-dir outputs/stage2_cache ^
  --calibrator-path outputs/calibrator.json
```

预期结果：

- `outputs/stage2_benchmark/metrics/main_table.csv` 中能看到各 scorer 的 AUC/ECE。
- `ours` 的表现足以支撑进入第三阶段筛数据。

下一步用途：

- 验证第一阶段 scorer 是否能作为数据质量筛选依据。

### Step 6：生成第三阶段候选池

把第一阶段校准后的质量分写回候选样本：

```json
{
  "id": "sample_001",
  "image_path": "data/images/sample_001.png",
  "text": "...",
  "question": "...",
  "answer": "...",
  "qtype": "open",
  "meta": {
    "calibrated_score": 0.83
  }
}
```

保存为：

```text
data/stage3_candidates.jsonl
```

下一步用途：

- 第三阶段 `ours` 按 `calibrated_score` 排序取 topN。

### Step 7：补齐第三阶段 probe 和 benchmark

需要创建：

```text
data/stage3_probe.jsonl
data/benchmarks/sciqa.jsonl
data/benchmarks/chartqa.jsonl
data/benchmarks/mmbench.jsonl
```

如果暂时只想 mock 跑通，可以把 `experiment.yaml` 的 benchmark 名字改成你实际提供的小 benchmark 文件名。

下一步用途：

- `probe_set` 用于 `collapse_mon`。
- `benchmarks` 用于 `eval_down`。

### Step 8：先用第三阶段 mock 后端跑通

```bash
python -m stage3_eval.run_all --config stage3_eval/configs/experiment.yaml
```

预期结果：

- `stage3_eval/results/summary.csv`
- 每组都有 `filtered_*.jsonl`、`train_*.json`、`eval.json`、`collapse.json`。

下一步用途：

- 验证第三阶段完整编排、路径解析、断点续跑、结果汇总。

### Step 9：切到真实训练和真实推理

修改：

- `stage3_eval/configs/experiment.yaml` 的 `train_backend` 为 `llamafactory` 或 `swift`。
- 注入真实 `runner=VLLMInferenceRunner(...)`。
- 注入真实 `probe_model_factory=load_with_adapter(...)`。
- 为 `strong_api` 注入真实 `quality_fn`。

预期结果：

- 得到三组真实 adapter。
- 得到正式 benchmark 对比和视觉依赖监控结果。

## 6. 当前仓库最小可验证命令清单

第一阶段 mock：

```bash
python -m qa_quality_scorer.cli_score --input data/sample.jsonl --output outputs/stage1_scores.jsonl --model-backend mock
```

第二阶段模板校验：

```bash
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.template.jsonl
```

第二阶段 mock benchmark：

```bash
python -m stage2_benchmark.run_benchmark --eval-set data/eval_set_labeled.template.jsonl --scorers mock --output-dir outputs/stage2_benchmark --cache-dir outputs/stage2_cache
```

全量单元测试：

```bash
python -m pytest -q
```

## 7. 一句话总览

当前仓库已经能用样例数据验证“读入 QA -> mock 打分 -> eval set 校验 -> mock benchmark 出指标”的第一、第二阶段流程。下一步真正缺的是正式图片/QA 数据、第二阶段标注集、第一阶段真实 VLM/API 后端、校准器产物，以及第三阶段候选池、probe、benchmark 数据。
