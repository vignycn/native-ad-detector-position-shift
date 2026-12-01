#!/usr/bin/env python3
"""配对比较与统计检验：从已保存的结果重算论文中各项对比，不需要重新训练。

一、位置干预：广告挪到开头与末尾的召回率之差。
二、各种训练方式（逐句检测、位置随机化、标签平滑、加入目标数据等）与基线的对比。
三、留出一种提示类型，以及留出类型上的位置干预。
四、外部数据 LLMAdBench 上各位置的召回率与误报率。
五、不依赖判定阈值的指标：AUROC、平均精确率，以及在目标测试集上事后选最优阈值能达到的 F1（阈值调整的上限）。

每项比较以随机种子为配对单位做双侧配对 t 检验，给出差值的 95% 置信区间；
同一组比较里按 Bonferroni 校正后仍显著的项标 *。
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent
MODELS = {"all-MiniLM-L6-v2": "MiniLM", "all-mpnet-base-v2": "MPNet", "ModernBERT-base": "ModernBERT"}
# 结果目录 → 与之配对的基线所在目录（按先后顺序找，优先同一台机器）
BASELINE_DIRS = {"results": ("results",), "results-gpu": ("results-gpu",), "results-5090": ("results-5090-ext", "results-gpu")}
EXTERNAL_DIRS = {"results": "results-ext", "results-5090": "results-5090-ext"}  # 逐句检测器所在目录 → 带外部数据评测的基线所在目录
OTHER = {"wgna24": "wgna25", "wgna25": "wgna24"}
POSITIONS = ("orig", "0.0", "0.5", "1.0")
LLMAD = ("front", "early", "late", "end")


def load_runs():
    """{(目录, 模型, 训练集, 条件, 训练方式): {种子: 各测试集的指标}}；每个种子另带 "_npz"，指向保存 logits 的文件。"""
    runs = defaultdict(dict)
    for directory in sorted({*BASELINE_DIRS, *EXTERNAL_DIRS.values(), *(d for ds in BASELINE_DIRS.values() for d in ds)}):
        for path in glob.glob(str(ROOT / directory / "*.json")):
            r = json.load(open(path))
            model = MODELS.get(r["model"].split("/")[-1])
            if model:
                runs[directory, model, r.get("train_data", "wgna25"), r["condition"], r.get("variant", "base")][r["seed"]] = {**r["tests"], "_npz": path[:-5] + ".npz"}
    return runs


def column(tests_by_seed, seeds, test, metric):
    return np.array([tests_by_seed[s][test]["raw"][metric] for s in seeds])


def paired(a, b):
    """b − a 的均值、95% 置信区间半宽和配对 t 检验的 p 值。"""
    d = b - a
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), half, stats.ttest_rel(a, b).pvalue


def ms(v):
    return f"{v.mean():.3f}±{v.std(ddof=1):.3f}"


def diff(a, b, family):
    mean, half, p = paired(a, b)
    return f"{mean:+.3f} [{mean - half:+.3f}, {mean + half:+.3f}] p={p:.4f}{'*' if p < 0.05 / family else ''}"


def name(key):
    directory, model, train, _, variant = key
    return f"{model:<10} 训练 {train[-2:]} {variant:<13} ({directory})"


def relocation(runs):
    keys = [k for k in sorted(runs) if k[0] in ("results", "results-gpu") and k[3] == "in-domain" and k[4] == "base"
            and all(f"{OTHER[k[2]]}@0.0" in t for t in runs[k].values())]
    print(f"\n# 一、位置干预：迁移测试上广告挪到各位置的召回率；差值为 末尾 − 开头（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds, target = sorted(runs[key]), OTHER[key[2]]
        r = {p: column(runs[key], seeds, f"{target}@{p}", "recall") for p in POSITIONS}
        same = int(max((r["1.0"] > r["0.0"]).sum(), (r["1.0"] < r["0.0"]).sum()))
        print(f"{name(key)} n={len(seeds)} | " + " / ".join(f"{r[p].mean():.3f}" for p in POSITIONS) + f" | {diff(r['0.0'], r['1.0'], len(keys))} | 方向一致的种子 {same}/{len(seeds)}")


def variants(runs):
    by_variant = defaultdict(list)
    for key in sorted(runs):
        if key[3] == "in-domain" and key[4] != "base" and key[0] in BASELINE_DIRS:
            by_variant[key[4]].append(key)
    print("\n# 二、训练方式与基线的对比（基线 → 该方式；差值为迁移 F1 的变化）")
    for variant, keys in by_variant.items():
        print(f"\n## {variant}（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
        for key in keys:
            base_key = next(((d, *key[1:4], "base") for d in BASELINE_DIRS[key[0]] if (d, *key[1:4], "base") in runs), None)
            if base_key is None:
                continue
            base, new, target = runs[base_key], runs[key], OTHER[key[2]]
            seeds = sorted(set(base) & set(new))
            if len(seeds) < 2:
                continue
            get = lambda r, test, metric: column(r, seeds, test, metric)
            f1 = get(base, target, "f1"), get(new, target, "f1")
            print(f"{name(key)} n={len(seeds)} 基线取自 {base_key[0]}\n"
                  f"    同分布 F1 {get(base, 'test', 'f1').mean():.3f}→{get(new, 'test', 'f1').mean():.3f} | 迁移 F1 {ms(f1[0])}→{ms(f1[1])} | {diff(*f1, len(keys))} | 上升的种子 {int((f1[1] > f1[0]).sum())}/{len(seeds)}\n    "
                  + " | ".join(f"{label} {get(base, target, m).mean():.3f}→{get(new, target, m).mean():.3f}"
                               for label, m in (("召回", "recall"), ("精确", "precision"), ("可信度", "mean_confidence"), ("ECE", "ece"), ("覆盖率", "coverage@1%risk"))))
            for label, r, test in (("基线", base, target), (variant, new, target), (f"{variant} 同分布", new, "test")):
                with_positions = [s for s in seeds if f"{test}@0.0" in r[s]]
                if with_positions:
                    print(f"    {label} 各位置召回（对照/开头/中间/末尾，{len(with_positions)} 个种子）: "
                          + " / ".join(f"{column(r, with_positions, f'{test}@{p}', 'recall').mean():.3f}" for p in POSITIONS))


def held_out(runs):
    keys = [k for k in sorted(runs) if k[3].startswith("prompt_type=")]
    if not keys:
        return
    print(f"\n# 三、留出一种提示类型（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds, r = sorted(runs[key]), runs[key]
        get = lambda test, metric: column(r, seeds, test, metric)
        print(f"{key[1]} {key[3]:<26} n={len(seeds)} | 召回 见过 {ms(get('seen', 'recall'))} → 留出 {ms(get('held_out', 'recall'))} {diff(get('seen', 'recall'), get('held_out', 'recall'), len(keys))}"
              f" | 留出 F1 {ms(get('held_out', 'f1'))} | 可信度 {get('held_out', 'mean_confidence').mean():.3f} | 覆盖率 {get('seen', 'coverage@1%risk').mean():.1%}→{get('held_out', 'coverage@1%risk').mean():.1%}")
        if "held_out@0.0" in r[seeds[0]]:
            rec = {p: get(f"held_out@{p}", "recall") for p in POSITIONS}
            print("    留出类型各位置召回（对照/开头/中间/末尾）: " + " / ".join(ms(rec[p]) for p in POSITIONS)
                  + f" | 末尾 − 开头 {diff(rec['0.0'], rec['1.0'], len(keys))} | 末尾 − 对照 {diff(rec['orig'], rec['1.0'], len(keys))}")


def external(runs):
    def recall(r, seeds):
        return {p: column(r, seeds, f"llmad@{p}", "recall") for p in LLMAD}

    def false_positive_rate(r, seeds):  # 各位置的测试集共用同一批负例，正负例各占一半
        return 1 - (2 * column(r, seeds, "llmad@front", "accuracy") - column(r, seeds, "llmad@front", "recall"))

    keys = [k for k in sorted(runs) if k[3] == "in-domain" and k[4] in ("base", "sent") and all("llmad@front" in t for t in runs[k].values())]
    if not keys:
        return
    print(f"\n# 四、LLMAdBench：广告在最前 / 靠前 / 靠后 / 最后时的召回率；差值为 最后 − 最前（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds = sorted(runs[key])
        rec = recall(runs[key], seeds)
        print(f"{name(key)} n={len(seeds)} | " + " / ".join(ms(rec[p]) for p in LLMAD) + f" | 误报率 {false_positive_rate(runs[key], seeds).mean():.3f} | {diff(rec['front'], rec['end'], len(keys))}")
    print("\n## 以逐句检测器为参照的差中差：整段检测器的（最后 − 最前）减去逐句检测器的（最后 − 最前）")
    pairs = [(key, (sent_dir, *key[1:4], "sent")) for sent_dir, base_dir in EXTERNAL_DIRS.items() for key in keys if key[0] == base_dir and key[4] == "base"]
    pairs = [(key, sent_key) for key, sent_key in pairs if len(set(runs[key]) & set(runs.get(sent_key, {}))) >= 2]
    for key, sent_key in pairs:
        seeds = sorted(set(runs[key]) & set(runs[sent_key]))
        full, sent = recall(runs[key], seeds), recall(runs[sent_key], seeds)
        print(f"{key[1]:<10} 训练 {key[2][-2:]} n={len(seeds)} | {diff(sent['end'] - sent['front'], full['end'] - full['front'], len(pairs))}")


def ranking(runs):
    def metrics(r, seeds, test):
        """各种子的 (AUROC, 平均精确率, 最优阈值下的 F1)，以两类 logit 之差为得分。"""
        rows = []
        for s in seeds:
            arrays = np.load(r[s]["_npz"])
            y, score = arrays[f"{test}_y"], arrays[f"{test}_logits"][:, 1] - arrays[f"{test}_logits"][:, 0]
            precision, recall, _ = precision_recall_curve(y, score)
            rows.append((roc_auc_score(y, score), average_precision_score(y, score), (2 * precision * recall / np.maximum(precision + recall, 1e-12)).max()))
        return np.array(rows).T

    keys = [k for k in sorted(runs, key=lambda k: (k[4] != "base", k[4], k[1], k[2])) if k[3] == "in-domain" and k[0] in BASELINE_DIRS]
    counts = defaultdict(int)
    for key in keys:
        counts[key[4]] += 1
    print("\n# 五、不依赖阈值的指标（迁移测试；差值为迁移 AUROC 相对基线的变化）")
    for key in keys:
        base_key = next(((d, *key[1:4], "base") for d in BASELINE_DIRS[key[0]] if (d, *key[1:4], "base") in runs), None)
        if base_key is None:
            continue
        seeds, target = sorted(set(runs[key]) & set(runs[base_key])), OTHER[key[2]]
        if len(seeds) < 2:
            continue
        auroc, ap, best_f1 = metrics(runs[key], seeds, target)
        line = (f"{name(key)} n={len(seeds)} | 同分布 AUROC {metrics(runs[key], seeds, 'test')[0].mean():.3f} | 迁移 AUROC {ms(auroc)} | 平均精确率 {ms(ap)}"
                f" | 默认阈值 F1 {column(runs[key], seeds, target, 'f1').mean():.3f} | 最优阈值 F1 {ms(best_f1)}")
        if key[4] != "base":
            line += f" | {diff(metrics(runs[base_key], seeds, target)[0], auroc, counts[key[4]])}"
        print(line)


if __name__ == "__main__":
    all_runs = load_runs()
    relocation(all_runs)
    variants(all_runs)
    held_out(all_runs)
    external(all_runs)
    ranking(all_runs)
