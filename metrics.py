"""校准与选择性预测指标。输入统一为概率矩阵 probs[N, K] 与真实标签 y[N]。"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

N_BINS = 10


def _bin_index(conf, n_bins=N_BINS):
    return np.minimum((conf * n_bins).astype(int), n_bins - 1)


def ece(probs, y, n_bins=N_BINS):
    """期望校准误差：各可信度分箱内 |准确率 - 平均可信度| 的加权平均。"""
    conf, correct = probs.max(1), probs.argmax(1) == y
    bins = _bin_index(conf, n_bins)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def brier(probs, y):
    """多类 Brier 分数，取值 [0, 2]，与 Fonseca 等（ACL 2026）的定义一致。"""
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def balanced_brier(probs, y, n_bins=N_BINS, repeats=20, seed=0):
    """平衡 Brier 分数（Fonseca 等，ACL 2026，算法 1）。

    每个可信度分箱内把预测正确与预测错误的样本下采样到相同数量，再在合并后的子集上算 Brier。
    原算法只做一次随机下采样；这里对 repeats 次采样取平均以降低方差（本实现的选择）。
    没有任何分箱同时含有正确与错误样本时返回 nan。
    """
    conf, correct = probs.max(1), probs.argmax(1) == y
    bins = _bin_index(conf, n_bins)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        keep = []
        for b in range(n_bins):
            right = np.flatnonzero((bins == b) & correct)
            wrong = np.flatnonzero((bins == b) & ~correct)
            k = min(len(right), len(wrong))
            if k:
                keep += [rng.choice(right, k, replace=False), rng.choice(wrong, k, replace=False)]
        if not keep:
            return float("nan")
        idx = np.concatenate(keep)
        scores.append(brier(probs[idx], y[idx]))
    return float(np.mean(scores))


def fit_temperature(logits, y):
    """温度缩放：在验证集上找使负对数似然最小的标量 T。"""
    def nll(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def risk_coverage(probs, y):
    """按可信度从高到低逐步接收样本，返回 (覆盖率, 该覆盖率下的错误率) 两条曲线。"""
    order = np.argsort(-probs.max(1), kind="stable")
    wrong = (probs.argmax(1) != y)[order]
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(wrong) / n


def aurc(probs, y):
    """风险-覆盖率曲线下面积，越小说明可信度越能把错误排到后面。"""
    _, risk = risk_coverage(probs, y)
    return float(risk.mean())


def coverage_at_risk(probs, y, max_risk):
    """在错误率不超过 max_risk 的前提下，最多能自动处理多大比例的样本。"""
    coverage, risk = risk_coverage(probs, y)
    ok = np.flatnonzero(risk <= max_risk)
    return float(coverage[ok[-1]]) if len(ok) else 0.0


def summarize(logits, y, temperature=1.0):
    """一组 logits 的全部指标；temperature 不为 1 时即为温度缩放后的结果。"""
    probs = softmax(logits / temperature, axis=1)
    pred = probs.argmax(1)
    tp = int(((pred == 1) & (y == 1)).sum())
    precision = tp / max(int((pred == 1).sum()), 1)
    recall = tp / max(int((y == 1).sum()), 1)
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "mean_confidence": float(probs.max(1).mean()),
        "ece": ece(probs, y),
        "brier": brier(probs, y),
        "bbs": balanced_brier(probs, y),
        "aurc": aurc(probs, y),
        "coverage@1%risk": coverage_at_risk(probs, y, 0.01),
    }
