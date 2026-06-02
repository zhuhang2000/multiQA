"""stage2_benchmark: 第二阶段 Benchmark Evaluation Framework。

目标不是训练新模型，而是搭建一个可复现的"验秤实验框架"：
用带可靠真值标签的 eval set，比较不同 scorer 预测真值的能力。

三个角色：
    scorer       — 被评测的"考生"（ours / rc2 / majority / strong_api 等）。
    ground truth — 规则判定或人工标注得到的标准答案，绝不能来自模型。
    metrics      — 判卷规则（ROC-AUC / PR-AUC / Precision@K / ECE 等）。
"""

__version__ = "0.1.0"
