# MultiQA: 多模态 QA 数据筛选与对照微调评估管线

本仓库是一个用于多模态 VLM（视觉语言模型）训练数据治理的完整科研与工程管线。其核心任务是：**设计一套多维度打分机制，从海量候选数据中精确筛出高价值、图像强依赖的 QA 对，并通过下游的严格控制变量对照微调，证明本方法筛出的数据能为多模态大模型带来更显著的性能提升。**

---

## 🌐 整体三阶段架构设计

整个系统由以下三个渐进式阶段构成，具备高内聚、低耦合的模块设计：

```mermaid
graph TD
    %% 阶段一
    subgraph Stage1["第一阶段: 数据打分与校准 (qa_quality_scorer)"]
        Candidates["候选 QA 数据集"] --> FourScorer["四维打分器 (FourComponentScorer)"]
        FourScorer --> SV["四维得分向量 (s_vis, s_txt, s_stab, s_recon)"]
        SV --> Calibrator["逻辑回归校准器 (LogisticCalibrator)"]
        Calibrator --> FinalScore["融合概率分数"]
    end

    %% 阶段二
    subgraph Stage2["第二阶段: 评测与验秤 (stage2_benchmark)"]
        LabeledEval["已标注评估集"] --> Validate["前置数据校验 (validate_eval_set.py)"]
        Validate --> BenchmarkRunner["跑分评测 (run_benchmark.py)"]
        Scorers["Scorers 候选 (ours / rc2 / majority 等)"] --> BenchmarkRunner
        BenchmarkRunner --> MainTable["主对比表 (main_table.csv)"]
    end

    %% 阶段三
    subgraph Stage3["第三阶段: 下游对照微调 (stage3_eval)"]
        CandidatesPool["下游微调候选池"] --> Filter["等量筛选 (filter.py)"]
        Filter --> Prepare["格式转换 (prepare_data.py)"]
        Prepare --> TrainLora["串行 LoRA 微调 (train_lora.py)"]
        TrainLora --> EvalDown["下游测试跑分 (eval_down.py)"]
        TrainLora --> CollapseMon["视觉崩溃监控 (collapse_mon.py)"]
        EvalDown --> Summary["实验汇总表 (summary.csv)"]
        CollapseMon --> Summary
    end

    %% 关联
    FinalScore -.->|注入元数据| CandidatesPool
    Calibrator -.->|导出 calibrator.json| BenchmarkRunner
```

---

## 📂 项目目录结构说明

- **[qa_quality_scorer](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/qa_quality_scorer)**：第一阶段四维打分核心。
  - `schema.py`：基础数据结构（`QAItem`、`ScoreVector`等）。
  - `model.py`：模型抽象层。隔离底层推理引擎，支持 `MockVLMScorer` 与 `QwenVLScorer`（可拓展 vLLM / Transformers 后端）。
  - `scorer.py`：核心四维质量打分（消融视觉依赖 `s_vis`、文本依赖 `s_txt`、测试稳定性 `s_stab` 与重建性 `s_recon`）。
  - `calibrate.py`：使用逻辑回归对四维分数进行综合校准拟合。
- **[stage2_benchmark](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/stage2_benchmark)**：第二阶段“验秤框架”。
  - `validate_eval_set.py`：评估集前置强制检验规则。
  - `run_benchmark.py`：横向对比评测多种打分器（Ours、RC²、V-Loop 等）区分能力的跑分入口。
- **[stage3_eval](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/stage3_eval)**：第三阶段下游对照微调实验。
  - `filter.py` / `prepare_data.py`：多策略等量筛选数据并转换为 LLaMA-Factory 所需的格式。
  - `train_lora.py`：串行拉起多组 LoRA 适配器训练（支持断点续跑与显存自动释放）。
  - `eval_down.py` / `collapse_mon.py`：跑分评测与视觉坍塌（S_vis 下跌）监控。
  - `run_all.py`：串行编排全链路对照实验的主控入口。
- **[tests](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/tests)**：系统的完整单元测试与集成测试保障。

---

## 🛠️ 快速上手与运行指令

项目默认全部运行在 **Mock 推理引擎** 下以支持免 GPU / 免真实模型环境快速跑通冒烟流程。

### 1. 运行第一阶段打分
```bash
python -m qa_quality_scorer.cli_score \
  --input data/sample.jsonl \
  --output outputs/scores.jsonl \
  --model-backend mock
```

### 2. 运行第二阶段 Benchmark 对比
在准备好真实标注数据后，先通过 `[validate_eval_set.py](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/stage2_benchmark/validate_eval_set.py)` 进行前置数据校验，规避单类别等导致算不出 AUC 的硬性数据问题，再拉起跑分：
```bash
# 1. 校验数据分布与格式规范
python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.template.jsonl

# 2. 横向对比跑分
python -m stage2_benchmark.run_benchmark \
  --eval-set data/eval_set_labeled.template.jsonl \
  --scorers mock,ours,rc2,vloop \
  --output-dir outputs/stage2_benchmark
```
关于已标注评估集的数据定义及判定逻辑，可查看说明文档：[eval_set_labeled.template.README.md](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/data/eval_set_labeled.template.README.md)。

### 3. 运行第三阶段下游对照实验
一键串行跑完三组对照组数据筛选、格式准备、训练（Mock 版）、下游 Benchmarks 测试、视觉坍塌监控，并汇总生成对比表 `summary.csv`：
```bash
python -m stage3_eval.run_all --config stage3_eval/configs/experiment.yaml
```

---

## ⚖️ 铁律与设计原则

- **唯一变量原则（控制变量）**：为了使下游微调实验成立，三组对照（`random`、`ours`、`strong_api`）的唯一变量是**数据来源**。所有的 LoRA 训练超参由 `[base_train.yaml](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/stage3_eval/configs/base_train.yaml)` 唯一集中控制，任何实验组在 `config.py` 解析时擅自包含训练超参都会被强制报错阻断。
- **高内聚低耦合**：打分器、评测框架、监控器均面向抽象的模型基类编程，绝不反向污染。切换 Qwen 推理后端或接入 vLLM 仅需在 `[model.py](file:///c:/Users/hang/Desktop/Workspace/claude/AI-Lab/multiQA/qa_quality_scorer/model.py)` 的具体子类中注入加载和 answer 推理实现，上层框架逻辑无需做任何修改。
- **稳健的断点续跑**：由于多模态微调与推理过程极其耗费算力和时间，第三阶段的训练（通过 `.done` 状态文件）与评估打分（通过缓存机制 `ScoreCache`）均提供了完备的断点恢复机制，保证挂掉重启时无需从头重算。
