"""stage3_eval: 第三阶段下游对照实验框架。

目标：在单卡 A100、Qwen-VL-7B + LoRA 的设定下，做一组严格对照实验，
验证「用我们的秤（第一阶段校准分）筛出的数据」是否真的训得更好。

铁律（实验成立的根）：
    三组对照的【唯一变量】是数据来源（random / ours / strong_api），
    所有训练超参由 configs/base_train.yaml 单点控制、三组强制一致。
    这一约束由 config.py 在结构上保证——各组配置里出现任何训练超参都会报错，
    不能靠人记得手填一致。

五个落地模块（复用第一/二阶段底座，不重复造轮子）：
    filter.py        用不同方法各筛一份【等量】数据。
    prepare_data.py  筛出的 QA -> 训练后端要求的格式（每组一个 train_{method}.json）。
    train_lora.py    调成熟后端（LLaMA-Factory / ms-swift）串行跑三组，不手写 trainer。
    eval_down.py     benchmark 跑分 + 题型分层 + 污染检查。
    collapse_mon.py  视觉依赖监控，直接复用第一阶段 S_vis。
    run_all.py       串行编排，带日志与断点续跑。
"""

__version__ = "0.1.0"
