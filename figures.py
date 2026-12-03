#!/usr/bin/env python3
"""根据已保存的结果画论文的图（PDF 矢量图 + PNG 预览），默认输出到 figures/，可用第一个参数指定目录。

Fig1 广告起点位置分布；Fig2 风险-覆盖率曲线；Fig3 位置干预下的召回率；Fig4 2024→2025 方向的逐步对齐；
Fig5 外部数据 LLMAdBench 上广告在四个位置时的召回率；Fig6 使用少量带标签目标数据的三种做法。
读取主设置（results-std/）的结果。图中文字用英文（投稿稿用），线型与标记同时区分各条曲线，黑白打印可读。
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

from compare import EXTERNAL_DIRS, LLMAD, MAIN, OTHER, SHOTS, column, load_runs
from data import load_split
from decompose import MODELS, ladder
from metrics import risk_coverage

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "figures"
STYLES = {"MiniLM": ("o", "-", "#1b6ca8"), "MPNet": ("s", "--", "#c1440e"), "ModernBERT": ("^", ":", "#2e7d32"), "DeBERTa": ("D", "-.", "#6a3d9a")}
SPREAD = 0.05  # 同一横坐标上各模型的点错开的间距
YEAR = {"wgna24": "2024", "wgna25": "2025"}
PROMPT_TYPES = ("rewrite", "base", "question", "end", "call_to_action")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def runs(prefix, train):
    return [np.load(p) for p in sorted(glob.glob(str(ROOT / f"{prefix}-{train}-in-domain-std-s?.npz")))]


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
    right.boxplot(groups, orientation="horizontal", showfliers=False, widths=0.6, medianprops={"color": "black"})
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
    axes[0].text(0.9, 0.014, "1% risk", fontsize=7, color="gray", ha="right")
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, "Fig2")


def seeds_and_mean(ax, x, values, marker, line, color, label):
    """values 为 种子 × 条件：每个种子画一个半透明的小点，各条件的均值连成线。五个种子时比误差线更直接。"""
    for row in values:
        ax.plot(x, row, marker=marker, linestyle="none", color=color, alpha=0.35, markersize=3, markeredgewidth=0)
    ax.plot(x, values.mean(0), marker=marker, linestyle=line, color=color, markersize=5, label=label)


def offset(i):
    return (i - (len(STYLES) - 1) / 2) * SPREAD


def fig_relocation():
    conditions = ("0.0", "0.25", "0.5", "0.75", "1.0")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (train, target) in zip(axes, (("wgna24", "wgna25"), ("wgna25", "wgna24"))):
        for i, (name, prefix) in enumerate(MODELS):
            marker, line, color = STYLES[name]
            recall = np.array([[(a[f"{target}@{c}_logits"].argmax(1) == 1)[a[f"{target}@{c}_y"] == 1].mean() for c in conditions]
                               for a in runs(prefix, train)])
            seeds_and_mean(ax, np.arange(len(conditions)) + offset(i), recall, marker, line, color, name)
        ax.set_xticks(range(len(conditions)), ["0\n(start)", "0.25", "0.5", "0.75", "1\n(end)"])
        ax.set(title=f"Trained on {YEAR[train]}, tested on {YEAR[target]}", xlabel="Relative position the ad is moved to", ylim=(0, 1))
    axes[0].set_ylabel("Ad recall")
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower center")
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
        ax.errorbar(x + offset(i), recall, yerr=sd, marker=marker, linestyle=line, color=color, capsize=2, markersize=5, label=f"{name}, trained on 2024")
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
                    ax.errorbar(x + offset(i), recall.mean(1), yerr=recall.std(1, ddof=1), marker=marker, linestyle=line, color=color, label=label, **style)
                else:
                    ax.plot(x, recall.mean(1), marker=marker, linestyle=line, color=color, label=label, **style)
        ax.set_xticks(x, ("Front", "Early", "Late", "End"))
        ax.set(title=f"Trained on WGNA {YEAR[train]}", xlabel="Ad position in LLMAdBench", ylim=(0, 0.8))
    axes[0].set_ylabel("Ad recall")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.03))
    save(fig, "Fig5")


def fig_shots():
    """每个模型一格、每个迁移方向一行：使用 0、50、200、1000 条带标签的目标样本时，目标版测试集上的 F1。

    三条线为先源后目标的顺序微调、把目标样本并入训练集、只用目标样本；小点为各个种子，线为均值。
    前两条线在 0 条处共用同一个基线。
    """
    results = load_runs()
    methods = (("seq{k}+ep10", "Source, then target (sequential)", "o", "-", "#1b6ca8"), ("shot{k}", "Target added to source (pooled)", "s", "--", "#c1440e"),
               ("only{k}+ep20", "Target only", "^", ":", "#555555"))
    fig, axes = plt.subplots(2, len(STYLES), figsize=(7.2, 4.0), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08, "hspace": 0.1})
    x = np.arange(len(SHOTS) + 1)
    for row, train in zip(axes, YEAR):
        target = OTHER[train]
        for ax, name in zip(row, STYLES):

            def f1(variant):
                r = results[MAIN, name, train, "in-domain", variant]
                return column(r, sorted(r), target, "f1")

            for template, label, marker, line, color in methods:
                curve = [f1(template.format(k=k)) for k in SHOTS]
                with_baseline = not template.startswith("only")
                seeds_and_mean(ax, x if with_baseline else x[1:], np.array([f1("base"), *curve] if with_baseline else curve).T, marker, line, color, label)
            ax.set_xticks(x, ("0", *(str(k) for k in SHOTS)))
            ax.tick_params(axis="x", labelsize=7.5)
            ax.set_ylim(0, 1)
            if train == "wgna24":
                ax.set_title(name)
        row[0].set_ylabel(f"F1 on {YEAR[target]}\n(source: {YEAR[train]})")
    fig.supxlabel("Labelled target samples", fontsize=9, y=0.02)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, "Fig6")


if __name__ == "__main__":
    fig_positions()
    fig_risk_coverage()
    fig_relocation()
    fig_ladder()
    fig_llmad()
    fig_shots()
    print(f"已输出到 {OUT}")
