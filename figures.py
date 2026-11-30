#!/usr/bin/env python3
"""根据已保存的结果画论文的三张图（PDF 矢量图 + PNG 预览），默认输出到 figures/，可用第一个参数指定目录。

Fig1 广告起点位置分布；Fig2 风险-覆盖率曲线；Fig3 位置干预下的召回率。
图中文字用英文（投稿稿用），线型与标记同时区分各条曲线，黑白打印可读。
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from data import load_split
from metrics import risk_coverage

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "figures"
MODELS = (  # 显示名、结果文件前缀；较大模型用服务器结果
    ("MiniLM", "results/sentence-transformers-all-MiniLM-L6-v2"),
    ("MPNet", "results-gpu/sentence-transformers-all-mpnet-base-v2"),
    ("ModernBERT", "results-gpu/answerdotai-ModernBERT-base"),
)
STYLES = {"MiniLM": ("o", "-", "#1b6ca8"), "MPNet": ("s", "--", "#c1440e"), "ModernBERT": ("^", ":", "#2e7d32")}
YEAR = {"wgna24": "2024", "wgna25": "2025"}
PROMPT_TYPES = ("rewrite", "base", "question", "end", "call_to_action")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def runs(prefix, train):
    return [np.load(p) for p in sorted(glob.glob(str(ROOT / f"{prefix}-{train}-in-domain-s?.npz")))]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ad_start(record):
    return min(s[0] for s in record["spans"]) / max(len(record["text"]), 1)


def fig_positions():
    ads = {d: [r for r in load_split(ROOT / "corpus" / d, "train") if r["label"] == 1 and r["spans"]] for d in YEAR}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.75})
    bins = np.linspace(0, 1, 21)
    left.hist([ad_start(r) for r in ads["wgna24"]], bins, density=True, histtype="stepfilled", color="#1b6ca8", alpha=0.45, label="WGNA 2024")
    left.hist([ad_start(r) for r in ads["wgna25"]], bins, density=True, histtype="step", color="#c1440e", hatch="///", linewidth=1.2, label="WGNA 2025")
    left.set(xlabel="Relative start position of the ad", ylabel="Density", xlim=(0, 1))
    left.legend(frameon=False)
    groups = [[ad_start(r) for r in ads["wgna25"] if r.get("prompt_type") == t] for t in PROMPT_TYPES]
    right.boxplot(groups, vert=False, showfliers=False, widths=0.6, medianprops={"color": "black"})
    right.set_yticks(range(1, len(PROMPT_TYPES) + 1), [f"{t} (n={len(g)})" for t, g in zip(PROMPT_TYPES, groups)])
    right.set(xlabel="Relative start position (WGNA 2025)", xlim=(0, 1))
    right.invert_yaxis()
    save(fig, "Fig1")


def fig_risk_coverage():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    grid = np.linspace(0.01, 1, 200)
    for ax, (train, target) in zip(axes, (("wgna24", "wgna25"), ("wgna25", "wgna24"))):
        for name, prefix in MODELS:
            marker, line, color = STYLES[name]
            for test, width, alpha in (("test", 0.9, 0.55), (target, 1.6, 1.0)):
                curves = []
                for a in runs(prefix, train):
                    coverage, risk = risk_coverage(softmax(a[f"{test}_logits"], 1), a[f"{test}_y"])
                    curves.append(np.interp(grid, coverage, risk))
                label = f"{name}, transfer" if test != "test" else f"{name}, in-distribution"
                ax.plot(grid, np.mean(curves, 0), linestyle=line, color=color, linewidth=width, alpha=alpha, label=label)
        ax.axhline(0.01, color="gray", linewidth=0.6)
        ax.set(title=f"Trained on {YEAR[train]}", xlabel="Coverage", xlim=(0, 1), ylim=(0, 0.3))
    axes[0].set_ylabel("Risk (error rate among accepted)")
    axes[0].text(0.02, 0.014, "1% risk", fontsize=7, color="gray")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, "Fig2")


def fig_relocation():
    conditions = ("0.0", "0.5", "1.0")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (train, target) in zip(axes, (("wgna24", "wgna25"), ("wgna25", "wgna24"))):
        for i, (name, prefix) in enumerate(MODELS):
            marker, line, color = STYLES[name]
            recall = np.array([[(a[f"{target}@{c}_logits"].argmax(1) == 1)[a[f"{target}@{c}_y"] == 1].mean() for c in conditions]
                               for a in runs(prefix, train)])
            x = np.arange(3) + (i - 1) * 0.06
            ax.errorbar(x, recall.mean(0), yerr=recall.std(0, ddof=1), marker=marker, linestyle=line, color=color, capsize=2, markersize=5, label=name)
        ax.set_xticks(range(3), ["start", "middle", "end"])
        ax.set(title=f"Trained on {YEAR[train]}, tested on {YEAR[target]}", xlabel="Position the ad is moved to", ylim=(0, 1))
    axes[0].set_ylabel("Ad recall")
    axes[0].legend(frameon=False)
    save(fig, "Fig3")


if __name__ == "__main__":
    fig_positions()
    fig_risk_coverage()
    fig_relocation()
    print(f"已输出到 {OUT}")
