#!/usr/bin/env python3
"""根据已保存的结果画论文的图（PDF 矢量图 + PNG 预览），默认输出到 figures/，可用第一个参数指定目录。

Fig1 广告起点位置分布；Fig2 风险-覆盖率曲线；Fig3 位置干预下的召回率；Fig4 2024→2025 方向的逐步对齐；
Fig5 外部数据 LLMAdBench 上广告在四个位置时的召回率；Fig6 加入少量目标数据训练后的迁移 F1。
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

from compare import BASELINE_DIRS, EXTERNAL_DIRS, LLMAD, OTHER, column, load_runs
from data import load_split
from decompose import ladder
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


def seeds_and_mean(ax, x, values, marker, line, color, label):
    """values 为 种子 × 条件：每个种子画一个半透明的小点，各条件的均值连成线。五个种子时比误差线更直接。"""
    for row in values:
        ax.plot(x, row, marker=marker, linestyle="none", color=color, alpha=0.35, markersize=3, markeredgewidth=0)
    ax.plot(x, values.mean(0), marker=marker, linestyle=line, color=color, markersize=5, label=label)


def fig_relocation():
    conditions = ("0.0", "0.5", "1.0")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (train, target) in zip(axes, (("wgna24", "wgna25"), ("wgna25", "wgna24"))):
        for i, (name, prefix) in enumerate(MODELS):
            marker, line, color = STYLES[name]
            recall = np.array([[(a[f"{target}@{c}_logits"].argmax(1) == 1)[a[f"{target}@{c}_y"] == 1].mean() for c in conditions]
                               for a in runs(prefix, train)])
            x = np.arange(3) + (i - 1) * 0.06
            seeds_and_mean(ax, x, recall, marker, line, color, name)
        ax.set_xticks(range(3), ["start", "middle", "end"])
        ax.set(title=f"Trained on {YEAR[train]}, tested on {YEAR[target]}", xlabel="Position the ad is moved to", ylim=(0, 1))
    axes[0].set_ylabel("Ad recall")
    axes[0].legend(frameon=False)
    save(fig, "Fig3")


def fig_ladder():
    steps = ("All ads,\noriginal position", "Moved to\nthe start", "+ base and rewrite\nprompts only",
             "+ GPT-4o family\nonly", "+ single-sentence\nads only")
    rows = ladder()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(rows))
    for i, name in enumerate(STYLES):
        marker, line, color = STYLES[name]
        recall, sd, ref, _ = (np.array(v) for v in zip(*(cells[name] for _, _, cells in rows)))
        ax.errorbar(x + (i - 1) * 0.06, recall, yerr=sd, marker=marker, linestyle=line, color=color, capsize=2, markersize=5, label=f"{name}, trained on 2024")
        ax.plot(x, ref, linestyle=line, color=color, linewidth=0.8, alpha=0.55, label=f"{name}, trained on 2025")
    ax.set_xticks(x, [f"{s}\n(n={n})" for s, (_, n, _) in zip(steps, rows)])
    ax.set(ylabel="Ad recall on the 2025 test ads", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
    save(fig, "Fig4")


def fig_llmad():
    """每个训练集一格：整段检测器（粗线，带种子间标准差）与逐句检测器（细线）在四个位置上的召回率。"""
    results = load_runs()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    x = np.arange(len(LLMAD))
    for ax, train in zip(axes, YEAR):
        for i, name in enumerate(STYLES):
            marker, line, color = STYLES[name]
            sent_dir, full_dir = next((s, f) for s, f in EXTERNAL_DIRS.items() if (f, name, train, "in-domain", "base") in results)
            for directory, variant, style in ((full_dir, "base", {"markersize": 5, "capsize": 2}), (sent_dir, "sent", {"linewidth": 0.8, "alpha": 0.55, "markersize": 3})):
                r = results[directory, name, train, "in-domain", variant]
                recall = np.array([column(r, sorted(r), f"llmad@{p}", "recall") for p in LLMAD])
                label = f"{name}, {'sentence-level' if variant == 'sent' else 'whole response'}"
                if variant == "base":
                    ax.errorbar(x + (i - 1) * 0.06, recall.mean(1), yerr=recall.std(1, ddof=1), marker=marker, linestyle=line, color=color, label=label, **style)
                else:
                    ax.plot(x, recall.mean(1), marker=marker, linestyle=line, color=color, label=label, **style)
        ax.set_xticks(x, ("Front", "Early", "Late", "End"))
        ax.set(title=f"Trained on WGNA {YEAR[train]}", xlabel="Ad position in LLMAdBench", ylim=(0, 0.8))
    axes[0].set_ylabel("Ad recall")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.03))
    save(fig, "Fig5")


def fig_shots():
    """每个迁移方向一格：训练集加入 0、50、200、1000 条目标样本后的迁移 F1（小点为各种子，线为均值）；空心标记为只用 200 条目标样本训练 20 轮的对照。"""
    results = load_runs()
    tiers = ("base", "shot50", "shot200", "shot1000")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    x = np.arange(len(tiers))
    for ax, train in zip(axes, YEAR):
        target = OTHER[train]
        for i, name in enumerate(STYLES):
            marker, line, color = STYLES[name]
            directory = next(d for d in BASELINE_DIRS if (d, name, train, "in-domain", "shot50") in results)
            base_dir = next(d for d in BASELINE_DIRS[directory] if (d, name, train, "in-domain", "base") in results)  # 同一台机器上的基线

            def f1(variant):
                r = results[base_dir if variant == "base" else directory, name, train, "in-domain", variant]
                return column(r, sorted(r), target, "f1")

            curve, only, offset = np.array([f1(v) for v in tiers]), f1("only200+ep20"), (i - 1) * 0.06
            seeds_and_mean(ax, x + offset, curve.T, marker, line, color, name)
            ax.plot(np.full(len(only), 2.32 + offset), only, marker=marker, linestyle="none", color=color, alpha=0.35, markersize=3, markeredgewidth=0)
            ax.plot(2.32 + offset, only.mean(), marker=marker, linestyle="none", color=color, markerfacecolor="white", markersize=5,
                    label=f"{name}, 200 target samples only")
        ax.set_xticks(x, ("0", "50", "200", "1000"))
        ax.set(title=f"Trained on WGNA {YEAR[train]}, tested on {YEAR[target]}", xlabel="Labelled target samples added to the training set", ylim=(0.3, 1.0))
    axes[0].set_ylabel("F1 on the other version")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.03))
    save(fig, "Fig6")


if __name__ == "__main__":
    fig_positions()
    fig_risk_coverage()
    fig_relocation()
    fig_ladder()
    fig_llmad()
    fig_shots()
    print(f"已输出到 {OUT}")
