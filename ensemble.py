#!/usr/bin/env python3
"""只用已保存的 logits 做三项补充分析，不需要重新训练。读取主设置（results-std/）的基线运行。

1) 五个种子的集成：对各种子的预测概率取平均，与单个模型的平均成绩对比；另看"五个种子全部一致时才采信"的做法。
2) 样本层面的不确定性：对随机种子和测试样本同时重抽样（两层自助法），给出迁移 F1 和位置效应（末尾 − 开头的召回率）的 95% 区间。
3) 主结果表的补充：各个种子的迁移 F1、AURC、漏检广告上的平均可信度，以及逻辑回归的成绩。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from compare import MAIN, MODELS, OTHER, column, load_runs
from metrics import summarize

ROOT = Path(__file__).resolve().parent
BASELINES = tuple((model, MAIN) for model in MODELS.values())  # 主结果表所用的基线
BOOTSTRAPS = 2000
SHOWN = (("F1", "f1"), ("精确", "precision"), ("召回", "recall"), ("可信度", "mean_confidence"), ("ECE", "ece"), ("覆盖率", "coverage@1%risk"), ("AURC", "aurc"))


def load(run, test):
    """各种子在同一测试集上的 logits（种子 × 样本 × 2）和标签。"""
    arrays = [np.load(run[s]["_npz"]) for s in sorted(run)]
    return np.stack([a[f"{test}_logits"] for a in arrays]), arrays[0][f"{test}_y"]


def auroc(logits, y):
    return roc_auc_score(y, logits[:, 1] - logits[:, 0])


def ensembles(runs):
    print("# 一、五个种子的集成（概率取平均）与单个模型平均成绩的对比")
    for model, directory in BASELINES:
        for train in ("wgna24", "wgna25"):
            run = runs[directory, model, train, "in-domain", "base"]
            for test, label in (("test", "同分布"), (OTHER[train], "迁移")):
                logits, y = load(run, test)
                single = [summarize(lg, y) for lg in logits]
                mean_probs = softmax(logits, axis=2).mean(0)
                combined = summarize(np.log(mean_probs), y)
                votes = logits.argmax(2)
                unanimous = (votes == votes[0]).all(0)
                print(f"{model:<10} 训练 {train[-2:]} {label}  "
                      + "  ".join(f"{name} {np.mean([m[key] for m in single]):.3f}→{combined[key]:.3f}" for name, key in SHOWN)
                      + f"  AUROC {np.mean([auroc(lg, y) for lg in logits]):.3f}→{auroc(np.log(mean_probs), y):.3f}"
                      + f"  ｜五个种子一致的样本 {unanimous.mean():.3f}，其中错误率 {(votes[0][unanimous] != y[unanimous]).mean():.3f}"
                      + f"，一致判错的样本中漏检占 {(y[unanimous & (votes[0] != y)] == 1).mean():.3f}，全部广告中五个种子都漏检的占 {(unanimous & (votes[0] == 0))[y == 1].mean():.3f}")


def two_level(statistic, logits_by_condition, y, rng):
    """对种子和样本同时有放回重抽样，返回统计量的 95% 区间。"""
    seeds, n = logits_by_condition[0].shape[0], len(y)
    values = []
    for _ in range(BOOTSTRAPS):
        s, i = rng.integers(0, seeds, seeds), rng.integers(0, n, n)
        values.append(statistic([lg[s][:, i] for lg in logits_by_condition], y[i]))
    return np.percentile(values, [2.5, 97.5])


def mean_f1(conditions, y):
    """各种子 F1 的均值；直接由预测计算，比调用 summarize 快得多。"""
    predicted = conditions[0].argmax(2) == 1
    tp = (predicted & (y == 1)).sum(1)
    return np.mean(2 * tp / np.maximum(predicted.sum(1) + (y == 1).sum(), 1))


def recall_difference(conditions, y):
    start, end = (lg.argmax(2)[:, y == 1].mean() for lg in conditions)
    return end - start


def uncertainty(runs):
    rng = np.random.default_rng(0)
    print("\n# 二、两层自助法（种子 × 样本）的 95% 区间；括号内为只按种子做 t 分布区间时的结果，供对照")
    for model, directory in BASELINES:
        for train in ("wgna24", "wgna25"):
            run, target = runs[directory, model, train, "in-domain", "base"], OTHER[train]
            seeds = sorted(run)
            logits, y = load(run, target)
            lo, hi = two_level(mean_f1, [logits], y, rng)
            f1 = column(run, seeds, target, "f1")
            print(f"{model:<10} 训练 {train[-2:]} 迁移 F1 {f1.mean():.3f} [{lo:.3f}, {hi:.3f}]（种子间标准差 {f1.std(ddof=1):.3f}）", end="")
            start, y_moved = load(run, f"{target}@0.0")
            end, _ = load(run, f"{target}@1.0")
            lo, hi = two_level(recall_difference, [start, end], y_moved, rng)
            print(f"  ｜末尾 − 开头 {recall_difference([start, end], y_moved):+.3f} [{lo:+.3f}, {hi:+.3f}]")


def details(runs):
    print("\n# 三、主结果表的补充：各个种子的迁移 F1、AURC（五个种子的均值）、漏检广告上模型判为无广告的平均可信度")
    for model, directory in BASELINES:
        for train in ("wgna24", "wgna25"):
            run, target = runs[directory, model, train, "in-domain", "base"], OTHER[train]
            seeds = sorted(run)
            logits, y = load(run, target)
            missed = (logits.argmax(2) == 0) & (y == 1)
            confidence = softmax(logits, axis=2).max(2)
            in_dist = column(run, seeds, "test", "f1")
            print(f"{model:<10} 训练 {train[-2:]}  迁移 F1 各种子 " + " / ".join(f"{v:.3f}" for v in column(run, seeds, target, "f1"))
                  + f"  同分布 F1 的范围 {in_dist.min():.3f}–{in_dist.max():.3f}  同分布 AURC {column(run, seeds, 'test', 'aurc').mean():.4f}  迁移 AURC {column(run, seeds, target, 'aurc').mean():.4f}"
                  + f"  漏检广告的平均可信度 {np.mean([c[m].mean() for c, m in zip(confidence, missed)]):.3f}")
    for train in ("wgna24", "wgna25"):
        tests = json.load(open(ROOT / MAIN / f"lr-{train}-in-domain-s0.json"))["tests"]
        print(f"逻辑回归   训练 {train[-2:]}  " + "  ".join(
            f"{label} 精确率 {tests[t]['raw']['precision']:.3f} AURC {tests[t]['raw']['aurc']:.4f}" for t, label in (("test", "同分布"), (OTHER[train], "迁移")))
              + "  迁移测试各位置的召回率 " + " / ".join(f"{tests[f'{OTHER[train]}@{p}']['raw']['recall']:.3f}" for p in ("orig", "0.0", "0.25", "0.5", "0.75", "1.0")))


if __name__ == "__main__":
    results = load_runs()
    ensembles(results)
    uncertainty(results)
    details(results)
