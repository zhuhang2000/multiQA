# 评估集数据模板说明

本目录下的 `eval_set_labeled.template.jsonl` 用于示范 Benchmark 评测集的数据格式。

> [!WARNING]
> JSONL 每一行必须是一个**合法且独立的 JSON 对象**。请勿在 `.jsonl` 文件中直接插入非 JSON 的文本注释，否则会导致脚本读取时崩溃。

---

## 1. 核心字段说明

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | string | 样本唯一标识符 |
| `image_path` | string/null | 图像文件路径，纯文本问答填 `null` |
| `question` / `answer` | string | 评估的问题与待打分的候选答案 |
| `reference_answer` | string | 真值参考答案（Ground Truth，不可来自待测模型） |
| `label` | int | 质量标签：`1`（高价值且答对） / `0`（答错或答案来自文本泄露） |
| `tags` / `failure_type` | list/string | 特征标签（如 `text_only_leak`）/ 失败类型（如 `not_grounded`） |

完整数据结构定义可参见 [schema.py](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/qa_quality_scorer/schema.py)。

---

## 2. 模板示例判定速查

| 样本 ID | label | 类别 | 判定理由 |
| :--- | :---: | :--- | :--- |
| `demo_pos_choice` | **1** | 正常正例 | 模型候选答案正确，且回答高度依赖图像。 |
| `demo_neg_wrong` | **0** | 答错负例 | 模型候选答案与 `reference_answer` 不符。 |
| `demo_neg_leak` | **0** | 文本泄露负例 | 回答虽对，但仅靠文本已泄露答案（属于 ours 打分的拦截核心）。 |
| `demo_neg_conflict` | **0** | 图文冲突负例 | 图文信息冲突时，模型盲信文本给出错误回答。 |
| `demo_pos_numeric` | **1** | 数值正例 | 答对且必须通过图像中提取的数据进行计算。 |
| `demo_pos_textonly` | **1** | 纯文本正例 | 无图像输入（`image_path` 为 `null`），仅依赖文本回答。 |

---

## 3. 数据校验与运行命令

录入真实数据后，请按照以下流程 **“先校验，再评测”**：

### 校验与跑分命令
```bash
# 1. 运行前置数据校验，排查硬错误（空文件、重复ID、单类别等）与软提醒
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.jsonl

# 2. 校验通过后，运行 Benchmark 对比跑分
python -m stage2_benchmark.run_benchmark --eval-set data/eval_set_labeled.jsonl --scorers ours,rc2,majority
```

### 校验规则与测试保障
- **硬拦截（非零退出）**：空文件、无已标注样本、单类别数据（算不出 AUC）、非法 label、重复 ID。
- **软提醒（警告日志）**：样本比例倾斜、图像文件缺失、负例缺少 `failure_type`、缺失题型 `qtype` 等。
- **单元测试**：在 `[test_stage2_validate_eval_set.py](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/tests/test_stage2_validate_eval_set.py)` 中有 9 个单元测试，覆盖所有校验规则并确保本模板文件可通过。
