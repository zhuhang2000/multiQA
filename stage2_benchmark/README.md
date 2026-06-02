# stage2_benchmark — Benchmark Evaluation Framework

## 1. 目标：这是一个"验秤框架"，不是训练框架

第二阶段不产出模型，产出的是一个**可复现的 benchmark**：

- **输入**：一批带可靠真值标签的 eval set + 多个 scorer 对同一批 QA 的打分结果。
- **输出**：主对比表（ROC-AUC / PR-AUC / Precision@K / ECE）、校准曲线、对抗子集分析图。

核心问题是：**在有真值标签的情况下，哪种 scorer 最能区分高质量和低质量的 QA？**

---

## 2. 三个角色

```
scorer      "考生" ── 各种打分方法（ours / rc2 / majority / strong_api 等）
ground truth "标准答案" ── 规则判定或人工标注，绝不来自模型
metrics     "判卷规则" ── ROC-AUC / PR-AUC / Precision@K / ECE / error analysis
```

这三者严格解耦：scorer 不知道 metrics 怎么算，metrics 不知道 scorer 内部实现，
ground truth 不调用任何模型。

---

## 3. 为什么 ground truth 不能用模型生成

如果用 GPT-4 / Gemini 来判断"答案是否正确"，然后再用 GPT-4 打分来和这个真值比较，
就是用 A 标 A，循环论证。评测的意义完全消失。

**真值只能来自**：
1. **客观规则**：选择题比较选项、数值题比较误差、填空题比较 token F1。
2. **人工标注**：人类专家独立判断后写入 JSONL / CSV。

强模型 API（StrongAPIScorer）只作为"考生"使用，评估它的 AUC 和 ECE，
绝不能进入 `ground_truth.py`。

---

## 4. 如何构造 eval set

### 方法一：从已有 QA JSONL 构建

```bash
python -m stage2_benchmark.eval_set.build_eval_set \
  --input data/candidate_qa.jsonl \
  --output data/eval_set.jsonl \
  --max-samples 1000 \
  --prefer-qtypes choice,numeric,blank \
  --seed 42
```

输出的 JSONL 中 `label=null`，需要后续由 `apply_ground_truth` 填充。

### 方法二：规则自动标注

```python
from stage2_benchmark.eval_set import EvalItem
from stage2_benchmark.eval_set.ground_truth import (
    CompositeGroundTruthProvider, apply_ground_truth
)
from stage2_benchmark.utils.io import read_eval_jsonl, write_eval_jsonl

items = read_eval_jsonl("data/eval_set.jsonl")
provider = CompositeGroundTruthProvider()  # ExistingLabel → Rule
items = apply_ground_truth(items, provider)
write_eval_jsonl(items, "data/eval_set_labeled.jsonl")
```

### 方法三：导出待人工标注

```python
from stage2_benchmark.eval_set.ground_truth import export_for_human_annotation
export_for_human_annotation(unlabeled_items, "data/to_annotate.jsonl")
# 人工填写 label 后，用 HumanAnnotationProvider 读回。
```

---

## 5. 如何接入第一阶段 ours

`OursCalibratedScorer` 已封装第一阶段的 `FourComponentScorer + LogisticCalibrator`。

通过 CLI 运行时，默认使用 MockVLMScorer + 合成校准器（仅供流程验证）：

```bash
python -m stage2_benchmark.run_benchmark \
  --eval-set data/eval_set_labeled.jsonl \
  --scorers ours \
  --output-dir outputs/stage2_benchmark \
  --cache-dir outputs/stage2_cache
```

正式评测时，先训练校准器并保存，再通过 `--calibrator-path` 注入：

```python
# 训练校准器（在有标签的训练集上）
from qa_quality_scorer.calibrate import LogisticCalibrator
calibrator = LogisticCalibrator()
calibrator.fit(train_score_vectors, train_labels)
calibrator.save("outputs/calibrator.json")
```

```bash
python -m stage2_benchmark.run_benchmark \
  --eval-set data/eval_set_labeled.jsonl \
  --scorers ours \
  --calibrator-path outputs/calibrator.json \
  --output-dir outputs/stage2_benchmark
```

---

## 6. 如何运行 benchmark

### Milestone 1 smoke test（验证流程）

```bash
python -m stage2_benchmark.run_benchmark \
  --eval-set tests/fixtures/tiny_eval_set.jsonl \
  --scorers mock \
  --output-dir outputs/stage2_smoke \
  --cache-dir outputs/stage2_cache
```

### Milestone 2（ours → AUC/ECE）

```bash
python -m stage2_benchmark.run_benchmark \
  --eval-set data/eval_set_labeled.jsonl \
  --scorers ours \
  --output-dir outputs/stage2_benchmark
```

### Milestone 3（主对比表）

```bash
python -m stage2_benchmark.run_benchmark \
  --eval-set data/eval_set_labeled.jsonl \
  --scorers ours,rc2,majority,vloop \
  --output-dir outputs/stage2_benchmark
```

---

## 7. 输出文件说明

```
outputs/stage2_benchmark/
  scores/{scorer_name}.jsonl          # 每条样本的打分结果（item_id / score / raw）
  metrics/main_table.csv              # 主对比表（所有 scorer 的 AUC / ECE 等）
  metrics/calibration_{name}.json     # 校准数据（ECE + reliability curve）
  metrics/adversarial_{name}.csv      # 对抗子集 FPR/FNR（M4）
  figures/reliability_{name}.png      # 校准曲线图
  figures/adversarial_{name}.png      # 对抗子集柱状图（M4）
```

---

## 8. 如何添加新 scorer

1. 在 `stage2_benchmark/scorers/` 下新建文件，继承 `Scorer`，实现 `score(item) -> ScoreResult`。
2. 在 `scorers/registry.py` 的 `_try_register()` 中添加注册条目。
3. 在 `run_benchmark.py` 的 `build_scorer()` 中添加实例化逻辑。

```python
class MyScorer(Scorer):
    name = "my_scorer"

    def score(self, item: EvalItem) -> ScoreResult:
        my_score = ...  # 你的逻辑
        return ScoreResult(item_id=item.id, scorer_name=self.name, score=my_score)
```

---

## 9. 如何解释各指标

| 指标 | 含义 | 越高越好？ |
|------|------|-----------|
| **ROC-AUC** | 随机正负样本对中 scorer 排序正确的概率。不受阈值影响，最常用。 | ✓ |
| **PR-AUC** | 精确率-召回率曲线下面积。正负样本不平衡时比 ROC-AUC 更敏感。 | ✓ |
| **Precision@K** | 在得分最高的 K 条中正样本的比例。模拟"取 Top-K 推荐"的准确率。 | ✓ |
| **ECE** | 期望校准误差。预测概率和实际准确率的差距。**只对 calibrated scorer 有解释意义**。 | ✗（越低越好）|
| **mean_score_positive/negative** | 正/负样本的平均得分差距。直观反映 scorer 的区分能力。 | 差距越大越好 |

---

## 10. 对抗子集的用途

对抗子集（adversarial subset）是专门设计来暴露 scorer 弱点的 hard cases：

| 标签 | 说明 | 主要测试什么 |
|------|------|-------------|
| `text_only_leak` | 文本直接透漏答案，图像无关 | scorer 是否误判为 grounded |
| `image_text_conflict` | 图文信息冲突 | scorer 是否能识别矛盾 |
| `ocr_error` | 文本中有 OCR 识别错误 | scorer 鲁棒性 |
| `table_numeric` | 需要数值/图表计算 | scorer 能否处理结构化信息 |
| `multi_hop` | 需要多步推理 | scorer 对复杂推理的支持 |

对抗子集上的 FPR（假阳性：把低质量 QA 判为高质量）是重点关注指标。
如果 rc2 / majority 在 `text_only_leak` 上 FPR 很高，说明 cycle consistency
容易被"文本已经能回答"的样本欺骗，这正是我们 ours 四维方案的设计动机。
