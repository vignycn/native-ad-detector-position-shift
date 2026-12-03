#!/usr/bin/env python3
"""少量目标数据重校准：只用已保存的 logits，不需要重新训练。读取主设置（results-std/）的基线运行。

从目标测试集随机抽 k 条带标签样本拟合校准参数，在其余样本上评估；每个种子重复抽样 20 次，再对各个种子取平均。
温度缩放只调可信度的锐度（不改变预测）；Platt 缩放另加一个偏置，可以移动判定阈值。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import minimize

from compare import MAIN, MODELS, OTHER, load_runs
from metrics import fit_temperature, summarize

SHOTS = (50, 100, 200, 500)
REPEATS = 20
SHOWN = ("f1", "recall", "ece", "coverage@1%risk")


def fit_platt(logits, y):
    """在 logit 差值上拟合 sigmoid(a·m + b)，返回等价的两列 logits 变换函数。"""
    margin = logits[:, 1] - logits[:, 0]

    def nll(params):
        z = params[0] * margin + params[1]
        return np.mean(np.logaddexp(0, z) - y * z)

    a, b = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead").x
    return lambda lg: np.stack([np.zeros(len(lg)), a * (lg[:, 1] - lg[:, 0]) + b], axis=1)


def recalibrate(logits, y, k, rng):
    """返回 {方法: 指标字典}，为 REPEATS 次随机抽样的平均。"""
    runs = {"不校准": [], "温度": [], "Platt": []}
    for _ in range(REPEATS):
        order = rng.permutation(len(y))
        fit, rest = order[:k], order[k:]
        runs["不校准"].append(summarize(logits[rest], y[rest]))
        runs["温度"].append(summarize(logits[rest], y[rest], fit_temperature(logits[fit], y[fit])))
        runs["Platt"].append(summarize(fit_platt(logits[fit], y[fit])(logits[rest]), y[rest]))
    return {name: {m: float(np.mean([r[m] for r in rs])) for m in SHOWN} for name, rs in runs.items()}


def main():
    rng, runs = np.random.default_rng(0), load_runs()
    print("# 用 k 条带标签的目标样本重校准（迁移测试；各个种子的均值，每个种子重复抽样 20 次）")
    for model in MODELS.values():
        for train in OTHER:
            run, target = runs[MAIN, model, train, "in-domain", "base"], OTHER[train]
            arrays = [np.load(run[s]["_npz"]) for s in sorted(run)]
            print(f"\n## {model} 训练 {train[-2:]} → 测试 {target[-2:]}（{len(arrays)} 个种子）")
            for k in SHOTS:
                per_seed = [recalibrate(a[f"{target}_logits"], a[f"{target}_y"], k, rng) for a in arrays]
                for name in per_seed[0]:
                    print(f"  k={k:<4}{name:<6}" + "  ".join(f"{metric} {np.mean([r[name][metric] for r in per_seed]):.3f}" for metric in SHOWN))


if __name__ == "__main__":
    main()
