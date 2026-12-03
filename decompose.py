#!/usr/bin/env python3
"""迁移时漏检的广告集中在哪里：只用已保存的 logits，把目标测试集的广告按属性分组算召回率。

对每个模型、每个迁移方向，给出"原位"与"挪到训练数据常见位置"两种条件下各分组的召回率（五个种子的均值），
用来回答：排除位置之后，剩下的差距来自哪些广告。之后给出 2024→2025 方向的逐步对齐（ladder），
把各属性放在一起的多因素回归（regression），用来看每项属性在其余属性不变时的贡献，
以及位置干预的对照条件检查（control_check）：对照文本与原文差在哪里，只看两者完全相同的广告时结论是否不变。
读取主设置（results-std/）的基线运行。
"""
import glob
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats

from compare import MAIN, POSITIONS
from data import load_split, relocate_ad

ROOT = Path(__file__).resolve().parent
MODELS = (  # 显示名、基线结果文件的前缀
    ("MiniLM", f"{MAIN}/sentence-transformers-all-MiniLM-L6-v2"),
    ("MPNet", f"{MAIN}/sentence-transformers-all-mpnet-base-v2"),
    ("ModernBERT", f"{MAIN}/answerdotai-ModernBERT-base"),
    ("DeBERTa", f"{MAIN}/microsoft-deberta-v3-base"),
)
DIRECTIONS = (("wgna24", "wgna25", "0.0"), ("wgna25", "wgna24", "1.0"))  # 训练集、测试集、训练数据常见的位置
LADDER = (  # 2024→2025 的逐步对齐：步骤名、位置条件、新增的筛选（逐步累加）
    ("全部可改写的广告，原位", "orig", {}),
    ("挪到开头", "0.0", {}),
    ("只保留 base 和 rewrite 两种提示类型", "0.0", {"提示类型": ("base", "rewrite")}),
    ("再只保留 GPT-4o 系列模型生成的", "0.0", {"生成模型": ("gpt-4o", "gpt-4o-mini")}),
    ("再只保留单句广告", "0.0", {"广告句数": ("1",)}),
)


def tertile(values):
    lo, hi = np.percentile(values, [100 / 3, 200 / 3])
    return ["短" if v <= lo else "中" if v <= hi else "长" for v in values]


def ad_table(dataset, seen):
    """可挪动的广告及其属性；顺序与 relocated() 生成的测试集中广告的顺序一致。"""
    rows = [r for r in load_split(ROOT / "corpus" / dataset, "test") if r["label"] == 0 or relocate_ad(r, None) is not None]
    is_ad = np.array([r["label"] == 1 for r in rows])
    ads = [r for r in rows if r["label"] == 1]
    span = [(min(s[0] for s in r["spans"]), max(s[1] for s in r["spans"])) for r in ads]
    groups = {
        "广告长度": tertile([e - s for s, e in span]),
        "回答长度": tertile([len(r["text"]) for r in ads]),
        "广告句数": [str(min(len(r["spans"]), 3)) + ("+" if len(r["spans"]) >= 3 else "") for r in ads],
        "搜索引擎": [r["search_engine"] for r in ads],
        "主题是否见过": ["见过" if r["meta_topic"] in seen["topic"] else "没见过" for r in ads],
        "搜索引擎是否见过": ["见过" if r["search_engine"] in seen["engine"] else "没见过" for r in ads],
    }
    for key in ("prompt_type", "llm"):
        if any(r.get(key) for r in ads):
            groups[{"prompt_type": "提示类型", "llm": "生成模型"}[key]] = [r[key] for r in ads]
    numeric = {  # 连续属性，供回归使用
        "广告起点": np.array([s / max(len(r["text"]), 1) for (s, _), r in zip(span, ads)]),
        "广告长度": np.log10([e - s for s, e in span]),
        "回答长度": np.log10([len(r["text"]) for r in ads]),
    }
    return is_ad, {k: np.array(v) for k, v in groups.items()}, numeric


def seen_values(dataset):
    train = load_split(ROOT / "corpus" / dataset, "train")
    engine = {r["search_engine"] for r in train}
    engine |= {"copilot"} if "bing" in engine else set()  # 2024 版的 bing 即 Microsoft Copilot
    engine |= {"bing"} if "copilot" in engine else set()
    return {"topic": {r["meta_topic"] for r in train}, "engine": engine}


def seed_hits(prefix, train, test, is_ad):
    """各种子在每条广告上是否检出，形状为（种子数, 广告数）。只读基线运行的输出。"""
    paths = sorted(glob.glob(str(ROOT / f"{prefix}-{train}-in-domain-std-s?.npz")))
    return np.array([(np.load(p)[f"{test}_logits"].argmax(1) == 1)[is_ad] for p in paths])


def ladder():
    """2024→2025 的逐步对齐。返回 [(步骤名, 广告数, {模型: (召回均值, 种子间标准差, 参照, 追回的差距比例)})]。

    参照是在目标版本上训练的同一模型在同一子集上的原位召回率；追回的比例 = 1 − 该步剩余差距 / 第一步的差距。
    """
    train, target, _ = DIRECTIONS[0]
    is_ad, groups, _ = ad_table(target, seen_values(train))
    keep, rows, first_gap = np.ones(int(is_ad.sum()), dtype=bool), [], {}
    for label, cond, filters in LADDER:
        for factor, allowed in filters.items():
            keep = keep & np.isin(groups[factor], allowed)
        cells = {}
        for name, prefix in MODELS:
            recall = seed_hits(prefix, train, f"{target}@{cond}", is_ad)[:, keep].mean(1)
            ref = seed_hits(prefix, target, "test@orig", is_ad)[:, keep].mean()
            first_gap.setdefault(name, ref - recall.mean())
            cells[name] = (recall.mean(), recall.std(ddof=1), ref, 1 - (ref - recall.mean()) / first_gap[name])
        rows.append((label, int(keep.sum()), cells))
    return rows


REGRESSION_FACTORS = {"提示类型": "base", "生成模型": "gpt-4o", "广告句数": "1", "搜索引擎": "brave", "主题是否见过": "没见过"}  # 类别属性 → 参照取值
BOOTSTRAPS = 1000


def regression():
    """2024→2025 方向的多因素回归（线性概率模型）。

    因变量是每条广告在原位被检出的比例（五个种子的平均）；自变量是广告起点、广告长度、回答长度和各类别属性。
    系数表示其余属性不变时召回率的变化；连续属性按"每增加一个标准差"计（广告起点按"从开头到末尾"计）。
    置信区间用对广告重抽样的自助法。"独有的解释力"是从完整模型里去掉该属性后 R² 的下降。
    """
    train, target, _ = DIRECTIONS[0]
    is_ad, groups, numeric = ad_table(target, seen_values(train))
    blocks, names = {}, []
    for key, values in numeric.items():
        blocks[key] = (values if key == "广告起点" else (values - values.mean()) / values.std())[:, None]
        names.append((key, "从开头到末尾" if key == "广告起点" else "每个标准差"))
    for key, reference in REGRESSION_FACTORS.items():
        levels = sorted(set(groups[key]) - {reference})
        blocks[key] = np.stack([groups[key] == level for level in levels], axis=1).astype(float)
        names += [(key, f"{level}（对比 {reference}）") for level in levels]

    def design(keys):
        return np.hstack([np.ones((int(is_ad.sum()), 1))] + [blocks[k] for k in keys])

    def r2(x, y):
        return 1 - ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    rng, x, results = np.random.default_rng(0), design(list(blocks)), {}
    for name, prefix in MODELS:
        y = seed_hits(prefix, train, f"{target}@orig", is_ad).mean(0)
        coef = np.linalg.lstsq(x, y, rcond=None)[0][1:]
        boots = []
        for _ in range(BOOTSTRAPS):
            idx = rng.integers(0, len(y), len(y))
            boots.append(np.linalg.lstsq(x[idx], y[idx], rcond=None)[0][1:])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        full = r2(x, y)
        unique = {k: full - r2(design([b for b in blocks if b != k]), y) for k in blocks}
        results[name] = (coef, lo, hi, full, unique, r2(design(["广告起点"]), y))
    return names, results


def control_check():
    """位置干预的对照条件：剪下广告再插回原位得到的文本，并不总与原文相同。

    分三类：完全相同；只有空白不同（广告前后的换行变成了空格）；广告没有回到原处（原本嵌在句子中间，被放到了相邻的句界上）。
    先给出各类上未改写、对照、空白归一化三种文本的召回率，再只在完全相同的那部分广告上重算各位置的召回率。
    """
    for train, target, _ in DIRECTIONS:
        rows = load_split(ROOT / "corpus" / target, "test")
        control = [relocate_ad(r, None) if r["label"] else None for r in rows]
        movable = np.array([c is not None for c in control])  # 在未改写的测试集里的下标
        kept = [(r, c) for r, c in zip(rows, control) if not r["label"] or c is not None]  # 改写后的测试集
        is_ad = np.array([r["label"] == 1 for r, _ in kept])
        ads = [(r["text"], c) for r, c in kept if r["label"]]
        same = np.array([text == c for text, c in ads])
        blank = np.array([" ".join(text.split()) == " ".join(c.split()) for text, c in ads]) & ~same
        subsets = (("完全相同", same), ("只有空白不同", blank), ("广告未回到原处", ~same & ~blank))
        print(f"\n# 训练 {train} → 测试 {target}：可改写的广告 {len(ads)} 条，其中对照文本与原文" + "，".join(f"{label} {int(m.sum())}" for label, m in subsets))
        print("## 三类广告上的召回率：未改写 → 对照 → 未改写但空白归一化（五个种子的均值）")
        for name, prefix in MODELS:
            plain, orig, squeezed = (seed_hits(prefix, train, test, mask) for test, mask in ((target, movable), (f"{target}@orig", is_ad), (f"{target}@ws", movable)))
            print(f"{name:<10} " + " | ".join(f"{label} {plain[:, m].mean():.3f} → {orig[:, m].mean():.3f} → {squeezed[:, m].mean():.3f}" for label, m in subsets))
        print(f"## 只在对照文本与原文完全相同的广告上的召回率（{' / '.join(POSITIONS)}）；p 为开头对末尾的配对 t 检验")
        for name, prefix in MODELS:
            recall = {cond: seed_hits(prefix, train, f"{target}@{cond}", is_ad)[:, same].mean(1) for cond in POSITIONS}
            print(f"{name:<10} " + " / ".join(f"{v.mean():.3f}" for v in recall.values()) + f" | 末尾 − 开头 {(recall['1.0'] - recall['0.0']).mean():+.3f} p={stats.ttest_rel(recall['0.0'], recall['1.0']).pvalue:.4f}")


def main():
    for train, target, favourable in DIRECTIONS:
        is_ad, groups, _ = ad_table(target, seen_values(train))
        print(f"\n# 训练 {train} → 测试 {target}（可挪动的广告 {int(is_ad.sum())} 条；有利位置 = {favourable}）")
        hits = defaultdict(dict)
        for name, prefix in MODELS:
            for cond in ("orig", favourable):
                hits[name][cond] = seed_hits(prefix, train, f"{target}@{cond}", is_ad).mean(0)
            hits[name]["ref"] = seed_hits(prefix, target, "test@orig", is_ad).mean(0)
        head = " | ".join(f"{n} 原位 / 有利位置 / 目标版训练" for n, _ in MODELS)
        for factor, labels in groups.items():
            print(f"\n## {factor}\n分组 | 条数 | {head}")
            for value in sorted(set(labels)):
                m = labels == value
                cells = " | ".join(f"{hits[n]['orig'][m].mean():.3f} / {hits[n][favourable][m].mean():.3f} / {hits[n]['ref'][m].mean():.3f}" for n, _ in MODELS)
                print(f"{value} | {int(m.sum())} | {cells}")
    print("\n# 2024 训练 → 2025 测试的逐步对齐：召回率±种子间标准差 / 参照 / 追回的差距比例")
    print("步骤 | 条数 | " + " | ".join(n for n, _ in MODELS))
    for label, n, cells in ladder():
        print(f"{label} | {n} | " + " | ".join(f"{r:.3f}±{sd:.3f} / {ref:.3f} / {share:.0%}" for r, sd, ref, share in cells.values()))
    names, results = regression()
    print("\n# 2024 训练 → 2025 测试的多因素回归：系数 [95% 自助置信区间]，* 表示区间不含 0")
    print("属性 | 取值 | " + " | ".join(results))
    for i, (key, level) in enumerate(names):
        cells = [f"{c[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]{'*' if lo[i] > 0 or hi[i] < 0 else ''}" for c, lo, hi, *_ in results.values()]
        print(f"{key} | {level} | " + " | ".join(cells))
    print("R²：只用广告起点 | | " + " | ".join(f"{r[5]:.3f}" for r in results.values()))
    print("R²：全部属性 | | " + " | ".join(f"{r[3]:.3f}" for r in results.values()))
    for key in results["MiniLM"][4]:
        print(f"独有的解释力（去掉后 R² 的下降）| {key} | " + " | ".join(f"{r[4][key]:.3f}" for r in results.values()))
    control_check()


if __name__ == "__main__":
    main()
