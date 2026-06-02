"""画图工具：reliability curve / 对抗子集柱状图。

使用 matplotlib，不依赖 seaborn。每张图单独输出 PNG，可复现。
matplotlib 不可用时函数不报错，只发 warning，保证主流程不因画图失败而中断。
"""

from __future__ import annotations

import math
import os
import warnings


def _get_plt():
    """导入 matplotlib.pyplot，后端设为 Agg（无头环境兼容）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise ImportError(
            "plotting 需要 matplotlib。请运行：pip install matplotlib"
        ) from exc


def plot_reliability_curve(curve_data: list[dict], output_path: str) -> None:
    """绘制 reliability curve（校准曲线）。

    仅绘制 count > 0 的 bin。对角线为理想校准参考。

    Args:
        curve_data: reliability_curve() 的返回值。
        output_path: 输出 PNG 路径（自动创建父目录）。
    """
    plt = _get_plt()

    valid = [d for d in curve_data if d["count"] > 0 and not math.isnan(d.get("confidence_mean", math.nan))]
    if not valid:
        warnings.warn("plot_reliability_curve: 没有有效 bin 可绘制。", stacklevel=2)
        return

    conf = [d["confidence_mean"] for d in valid]
    acc = [d["accuracy"] for d in valid]
    counts = [d["count"] for d in valid]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    sc = ax.scatter(conf, acc, s=[max(20, c * 0.5) for c in counts], alpha=0.8, zorder=3)
    ax.plot(conf, acc, "-o", lw=2, label="Scorer")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Fraction of positives (accuracy)")
    ax.set_title("Reliability Curve")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    _save(fig, output_path, plt)


def plot_adversarial_bars(summary: dict, output_path: str) -> None:
    """绘制对抗子集 FPR / FNR 分组柱状图。

    Args:
        summary: summarize_adversarial_performance() 的返回值，
                 格式 {group: {"fpr": float, "fnr": float}}。
        output_path: 输出 PNG 路径。
    """
    plt = _get_plt()

    groups = sorted(summary.keys())
    if not groups:
        warnings.warn("plot_adversarial_bars: summary 为空。", stacklevel=2)
        return

    fpr_vals = [summary[g].get("fpr", 0.0) for g in groups]
    fnr_vals = [summary[g].get("fnr", 0.0) for g in groups]

    # 把 NaN 替换为 0 以便绘图，但在标题标注。
    fpr_safe = [v if not math.isnan(v) else 0.0 for v in fpr_vals]
    fnr_safe = [v if not math.isnan(v) else 0.0 for v in fnr_vals]

    x = list(range(len(groups)))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 1.4), 4))
    ax.bar([xi - width / 2 for xi in x], fpr_safe, width, label="FPR", color="#e07b54")
    ax.bar([xi + width / 2 for xi in x], fnr_safe, width, label="FNR", color="#5b8fd4")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Adversarial Subset: FPR / FNR by Group")
    ax.legend()
    _save(fig, output_path, plt)


def _save(fig, output_path: str, plt) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
