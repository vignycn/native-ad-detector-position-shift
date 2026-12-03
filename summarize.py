#!/usr/bin/env python3
"""汇总一个结果目录下所有"同分布 + 跨数据集"实验：按模型、训练集与训练方式分组，对随机种子取均值 ± 标准差。

默认读取主设置的 results-std/；原设置的结果在 results/、results-gpu/、results-5090/，把目录名作为第一个参数。
"""
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = ("f1", "precision", "recall", "accuracy", "mean_confidence", "ece", "aurc", "coverage@1%risk")


def fmt(values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f}±{statistics.stdev(values):.3f}"


def main():
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # (模型, 训练集) → 测试集 → 指标 → [各种子的值]
    seeds = defaultdict(set)
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results-std"
    for path in glob.glob(str(Path(__file__).parent / results_dir / "*in-domain*.json")):
        r = json.load(open(path))
        key = (r["model"].split("/")[-1], r.get("train_data", "wgna25"), r.get("variant", "base"))
        seeds[key].add(r["seed"])
        for test, m in r["tests"].items():
            for metric in METRICS:
                groups[key][test][metric].append(m["raw"][metric])
            groups[key][test]["ece_temp"].append(m["temp_scaled"]["ece"])

    header = ("模型", "训练集", "训练方式", "测试集", "种子数", *METRICS, "ece_temp")
    print(" | ".join(header))
    for key in sorted(groups):
        for test in sorted(groups[key], key=lambda t: t != "test"):
            name = key[1] if test == "test" else test
            row = [key[0], key[1], key[2], name, str(len(seeds[key]))] + [fmt(groups[key][test][m]) for m in (*METRICS, "ece_temp")]
            print(" | ".join(row))


if __name__ == "__main__":
    sys.exit(main())
