#!/usr/bin/env python3
"""只用 results/ 里已保存的 logits 做两项事后分析，不需要重新训练。

1) 自助法 95% 置信区间：每个跨数据集测试集上的 F1 与 ECE。
2) 少量目标域样本重校准：从目标测试集随机抽 k 条带标签样本拟合校准参数，在其余样本上评估。
   温度缩放只调可信度的锐度（不改变预测）；Platt 缩放另加一个偏置，可以移动判定阈值。
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import minimize

from metrics import fit_temperature, summarize

ROOT = Path(__file__).resolve().parent
SHOTS = (50, 100, 200, 500)
REPEATS = 20
BOOTSTRAPS = 1000
SHOWN = ("f1", "recall", "ece", "coverage@1%risk")


def fit_platt(logits, y):
    """在 logit 差值上拟合 sigmoid(a·m + b)，返回等价的两列 logits 变换函数。"""
    margin = logits[:, 1] - logits[:, 0]

    def nll(params):
        z = params[0] * margin + params[1]
        return np.mean(np.logaddexp(0, z) - y * z)

    a, b = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead").x
    return lambda lg: np.stack([np.zeros(len(lg)), a * (lg[:, 1] - lg[:, 0]) + b], axis=1)


def bootstrap_ci(logits, y, rng):
    rows = []
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, len(y), len(y))
        m = summarize(logits[idx], y[idx])
        rows.append((m["f1"], m["ece"]))
    lo, hi = np.percentile(rows, [2.5, 97.5], axis=0)
    return f"F1 [{lo[0]:.3f}, {hi[0]:.3f}]  ECE [{lo[1]:.3f}, {hi[1]:.3f}]"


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
    rng = np.random.default_rng(0)
    for path in sorted(glob.glob(str(ROOT / "results" / "*in-domain-s*.json"))):
        result = json.load(open(path))
        arrays = np.load(path[:-5] + ".npz")
        for test in result["tests"]:
            if test == "test" or "@" in test:  # 只看跨数据集的原始测试集
                continue
            logits, y = arrays[f"{test}_logits"], arrays[f"{test}_y"]
            print(f"\n## {result['model'].split('/')[-1]}  {result.get('train_data', 'wgna25')}→{test}  种子 {result['seed']}")
            print("95% 置信区间  " + bootstrap_ci(logits, y, rng))
            for k in SHOTS:
                for name, m in recalibrate(logits, y, k, rng).items():
                    if name == "不校准" and k != SHOTS[0]:
                        continue
                    label = name if name == "不校准" else f"{name} k={k}"
                    print(f"  {label:<12}" + "  ".join(f"{metric} {m[metric]:.3f}" for metric in SHOWN))


if __name__ == "__main__":
    main()
