#!/usr/bin/env python3
"""配对比较与统计检验：从已保存的结果重算论文中各项对比，不需要重新训练。

一、位置干预：广告挪到各位置的召回率，末尾与开头之差，召回率随位置变化的斜率，以及只移动广告能追回多大比例的差距。
二、各种训练方式（逐句检测、位置随机化、空白归一化、标签平滑、加入目标数据等）与基线的对比。
三、使用带标签目标数据的三种做法之间的对比：并入训练集、只用目标数据、先源后目标的顺序微调。
四、留出一种提示类型，以及留出类型上的位置干预。
五、外部数据 LLMAdBench 上各位置的召回率与误报率；另按广告种子句出自 2024 版的哪个划分拆开重算（需要数据集）。
六、不依赖判定阈值的指标：AUROC、平均精确率，以及在目标测试集上事后选最优阈值能达到的 F1（阈值调整的上限）。
七、空白归一化：测试文本的连续空白压成单个空格后成绩的变化。
八、大模型零样本检测器（不训练，单次运行）。

默认读取主设置（带预热的常见微调设置，全部在同一台 RTX 5090 上训练，results-std/）；
加 --original 读取原设置（无预热）的结果，它们分布在三台机器上。

每项比较以随机种子为配对单位做双侧配对 t 检验，给出差值的 95% 置信区间；
同一组比较里按 Bonferroni 校正后仍显著的项标 *。
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MODELS = {"all-MiniLM-L6-v2": "MiniLM", "all-mpnet-base-v2": "MPNet", "ModernBERT-base": "ModernBERT", "deberta-v3-base": "DeBERTa"}
MAIN = "results-std"
# 结果目录 → 与之配对的基线所在目录（按先后顺序找，优先同一台机器）。主设置只有一个目录
BASELINE_DIRS = {MAIN: (MAIN,)}
EXTERNAL_DIRS = {MAIN: MAIN}  # 逐句检测器所在目录 → 带外部数据评测的基线所在目录
RELOCATION_DIRS = (MAIN,)  # 位置干预一节所用基线的目录
ORIGINAL = {  # 原设置：MiniLM 在本机，另两个模型先后在两块显卡上训练
    "BASELINE_DIRS": {"results": ("results",), "results-gpu": ("results-gpu",), "results-5090": ("results-5090-ext", "results-gpu")},
    "EXTERNAL_DIRS": {"results": "results-ext", "results-5090": "results-5090-ext"},
    "RELOCATION_DIRS": ("results", "results-gpu"),
}
OTHER = {"wgna24": "wgna25", "wgna25": "wgna24"}
POSITIONS = ("orig", "0.0", "0.25", "0.5", "0.75", "1.0")  # 对照（插回原位）与五个相对位置；原设置只评测了其中的 0.0、0.5、1.0
LLMAD = ("front", "early", "late", "end")
SHOTS = (50, 200, 1000)
BOOTSTRAPS = 2000  # 两层自助法的重抽样次数，与 ensemble.py 相同


def load_runs():
    """{(目录, 模型, 训练集, 条件, 训练方式): {种子: 各测试集的指标}}；每个种子另带 "_npz"，指向保存 logits 的文件。

    主设置目录里每次运行的训练方式都带 std 标记，这里去掉，使两种设置下的命名一致（基线都叫 base）。
    """
    runs = defaultdict(dict)
    for directory in sorted({*BASELINE_DIRS, *EXTERNAL_DIRS.values(), *(d for ds in BASELINE_DIRS.values() for d in ds)}):
        for path in glob.glob(str(ROOT / directory / "*.json")):
            r = json.load(open(path))
            model, variant = MODELS.get(r["model"].split("/")[-1]), r.get("variant", "base")
            if directory == MAIN:
                variant = "+".join(part for part in variant.split("+") if part != "std") or "base"
            if model and (directory == MAIN or model != "DeBERTa"):  # 原设置下 DeBERTa 的运行因权重按半精度加载而全部发散，结果无效
                runs[directory, model, r.get("train_data", "wgna25"), r["condition"], variant][r["seed"]] = {**r["tests"], "_npz": path[:-5] + ".npz"}
    return runs


def column(tests_by_seed, seeds, test, metric):
    return np.array([tests_by_seed[s][test]["raw"][metric] for s in seeds])


def positions_of(run, test):
    """该测试集实际评测过的位置条件。"""
    return [p for p in POSITIONS if all(f"{test}@{p}" in tests for tests in run.values())]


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


def baseline_of(runs, key):
    """与某次运行配对的基线：同一模型、同一训练集，按 BASELINE_DIRS 给出的顺序找。"""
    return next(((d, *key[1:4], "base") for d in BASELINE_DIRS[key[0]] if (d, *key[1:4], "base") in runs), None)


def threshold_free(npz_path, test):
    """(AUROC, 平均精确率, 最优阈值下的 F1)，以两类 logit 之差为得分。"""
    arrays = np.load(npz_path)
    y, score = arrays[f"{test}_y"], arrays[f"{test}_logits"][:, 1] - arrays[f"{test}_logits"][:, 0]
    precision, recall, _ = precision_recall_curve(y, score)
    return roc_auc_score(y, score), average_precision_score(y, score), (2 * precision * recall / np.maximum(precision + recall, 1e-12)).max()


def two_level_grouped(statistic, values, groups, rng):
    """statistic 的 95% 区间：对种子和样本组同时有放回重抽样，同一组的样本一起抽取。

    values 为 种子 × 样本 的数组；statistic 接收重抽样后的 values 和所抽样本的下标。
    """
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = []
    for _ in range(BOOTSTRAPS):
        seeds = rng.integers(0, len(values), len(values))
        samples = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        draws.append(statistic(values[seeds][:, samples], samples))
    return np.percentile(draws, [2.5, 97.5])


def relocation(runs):
    keys = [k for k in sorted(runs) if k[0] in RELOCATION_DIRS and k[3] == "in-domain" and k[4] == "base"
            and all(f"{OTHER[k[2]]}@0.0" in t for t in runs[k].values())]
    if not keys:
        return
    recall = {}
    for key in keys:
        seeds, target = sorted(runs[key]), OTHER[key[2]]
        recall[key] = {p: column(runs[key], seeds, f"{target}@{p}", "recall") for p in positions_of(runs[key], target)}
    order = " / ".join(recall[keys[0]])
    print(f"\n# 一、位置干预：迁移测试上广告挪到各位置的召回率（{order}）；差值为 末尾 − 开头（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        r = recall[key]
        same = int(max((r["1.0"] > r["0.0"]).sum(), (r["1.0"] < r["0.0"]).sum()))
        print(f"{name(key)} n={len(r['orig'])} | " + " / ".join(f"{v.mean():.3f}" for v in r.values()) + f" | {diff(r['0.0'], r['1.0'], len(keys))} | 方向一致的种子 {same}/{len(r['orig'])}")

    print(f"\n## 召回率随位置变化的斜率：每个种子上对各位置做最小二乘拟合，单位为从开头到末尾的召回率变化（{len(keys)} 项比较）")
    for key in keys:
        moved = [p for p in recall[key] if p != "orig"]
        slopes = np.array([np.polyfit([float(p) for p in moved], [recall[key][p][i] for p in moved], 1)[0] for i in range(len(recall[key]["orig"]))])
        print(f"{name(key)} | {diff(np.zeros(len(slopes)), slopes, len(keys))}")

    print("\n## 只移动广告能追回的召回差距比例 = (挪到该位置的召回 − 原位召回) / (目标版本上训练的同一模型的原位召回 − 原位召回)；按五个种子的均值计算，括号内为逐个种子计算的结果")
    for key in keys:
        reference = (key[0], key[1], OTHER[key[2]], *key[3:])
        if reference not in runs:
            continue
        r, ref = recall[key], column(runs[reference], sorted(runs[reference]), "test@orig", "recall").mean()
        share = lambda moved, orig: (moved - orig) / (ref - orig)
        print(f"{name(key)} 参照 {ref:.3f} 原位 {r['orig'].mean():.3f} | "
              + " | ".join(f"{p} {share(r[p].mean(), r['orig'].mean()):+.1%} ({', '.join(f'{v:+.0%}' for v in share(r[p], r['orig']))})" for p in r if p != "orig"))

    print(f"\n## 同分布测试上各位置的召回率（{order}）；差值为 末尾 − 开头")
    for key in keys:
        seeds = sorted(runs[key])
        r = {p: column(runs[key], seeds, f"test@{p}", "recall") for p in positions_of(runs[key], "test")}
        if r:
            print(f"{name(key)} n={len(seeds)} | " + " / ".join(f"{v.mean():.3f}" for v in r.values()) + f" | {diff(r['0.0'], r['1.0'], len(keys))}")


def variants(runs):
    by_variant = defaultdict(list)
    for key in sorted(runs):
        if key[3] == "in-domain" and key[4] != "base" and key[0] in BASELINE_DIRS:
            by_variant[key[4]].append(key)
    print("\n# 二、训练方式与基线的对比（基线 → 该方式；差值为迁移 F1 的变化）")
    for variant, keys in by_variant.items():
        print(f"\n## {variant}（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
        for key in keys:
            base_key = baseline_of(runs, key)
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
                with_positions = {s: r[s] for s in seeds if f"{test}@0.0" in r[s]}
                if with_positions:
                    shown = positions_of(with_positions, test)
                    print(f"    {label} 各位置召回（{' / '.join(shown)}，{len(with_positions)} 个种子）: "
                          + " / ".join(f"{column(r, list(with_positions), f'{test}@{p}', 'recall').mean():.3f}" for p in shown))


def target_data(runs):
    """使用带标签目标数据的三种做法两两比较。同一个种子、同一个 K 下，三种做法用的是同一批目标样本。

    只用目标数据的对照有多种训练轮数时，取轮数最多的一种。
    """
    kinds = (("并入", "shot"), ("只用目标", "only"), ("顺序", "seq"))
    groups = sorted({k[:4] for k in runs if k[3] == "in-domain" and k[0] in BASELINE_DIRS and re.match(r"(shot|only|seq)\d", k[4])})
    if not groups:
        return
    print("\n# 三、使用带标签目标数据的三种做法：并入训练集、只用目标数据、先源后目标的顺序微调（差值为目标版测试集上 F1 之差）")
    for k in SHOTS:
        rows = []
        for group in groups:
            found = {}
            for label, kind in kinds:
                names = [key[4] for key in runs if key[:4] == group and re.fullmatch(rf"{kind}{k}(\+ep\d+)?", key[4])]
                if names:
                    found[label] = runs[(*group, max(names, key=lambda v: int(v.partition("+ep")[2] or 0)))]
            if found:
                rows.append((group, found))
        pairs = (("并入", "顺序"), ("只用目标", "顺序"), ("只用目标", "并入"))
        family = {pair: sum(pair[0] in found and pair[1] in found for _, found in rows) for pair in pairs}
        print(f"\n## K = {k}（各项比较数与 Bonferroni 阈值：" + "，".join(f"{b} − {a} {n} 项 {0.05 / n:.4f}" for (a, b), n in family.items() if n) + "）")
        for group, found in rows:
            base_key, target = baseline_of(runs, (*group, "")), OTHER[group[2]]
            if base_key is None:
                continue
            seeds = sorted(set.intersection(*(set(r) for r in found.values())) & set(runs[base_key]))
            get = lambda r, test: column(r, seeds, test, "f1")
            print(f"{group[1]:<10} 训练 {group[2][-2:]} n={len(seeds)} ({group[0]})\n"
                  f"    目标 F1：基线 {ms(get(runs[base_key], target))} | " + " | ".join(f"{label} {ms(get(r, target))}" for label, r in found.items()) + "\n"
                  f"    源 F1：基线 {get(runs[base_key], 'test').mean():.3f} | " + " | ".join(f"{label} {get(r, 'test').mean():.3f}" for label, r in found.items()) + "\n    "
                  + " | ".join(f"{b} − {a} {diff(get(found[a], target), get(found[b], target), family[a, b])} 更高的种子 {int((get(found[b], target) > get(found[a], target)).sum())}/{len(seeds)}"
                               for a, b in pairs if a in found and b in found))


def held_out(runs):
    keys = [k for k in sorted(runs) if k[3].startswith("prompt_type=")]
    if not keys:
        return
    print(f"\n# 四、留出一种提示类型（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds, r = sorted(runs[key]), runs[key]
        get = lambda test, metric: column(r, seeds, test, metric)
        print(f"{key[1]} {key[3]:<26} n={len(seeds)} | 召回 见过 {ms(get('seen', 'recall'))} → 留出 {ms(get('held_out', 'recall'))} {diff(get('seen', 'recall'), get('held_out', 'recall'), len(keys))}"
              f" | 留出 F1 {ms(get('held_out', 'f1'))} | 可信度 {get('held_out', 'mean_confidence').mean():.3f} | 覆盖率 {get('seen', 'coverage@1%risk').mean():.1%}→{get('held_out', 'coverage@1%risk').mean():.1%}")
        shown = positions_of(r, "held_out")
        if shown:
            rec = {p: get(f"held_out@{p}", "recall") for p in shown}
            print(f"    留出类型各位置召回（{' / '.join(shown)}）: " + " / ".join(ms(v) for v in rec.values())
                  + f" | 末尾 − 开头 {diff(rec['0.0'], rec['1.0'], len(keys))} | 末尾 − 对照 {diff(rec['orig'], rec['1.0'], len(keys))}")


def external(runs):
    def recall(r, seeds):
        return {p: column(r, seeds, f"llmad@{p}", "recall") for p in LLMAD}

    def mean_f1(r, seeds):
        return np.mean([column(r, seeds, f"llmad@{p}", "f1") for p in LLMAD], axis=0)

    def false_positive_rate(r, seeds):  # 各位置的测试集共用同一批负例，正负例各占一半
        return 1 - (2 * column(r, seeds, "llmad@front", "accuracy") - column(r, seeds, "llmad@front", "recall"))

    def evaluated(variant):
        return [k for k in sorted(runs) if k[3] == "in-domain" and k[4] == variant and all("llmad@front" in t for t in runs[k].values())]

    keys = sorted(evaluated("base") + evaluated("sent"))
    if not keys:
        return
    print(f"\n# 五、LLMAdBench：广告在最前 / 靠前 / 靠后 / 最后时的召回率；差值为 最后 − 最前（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds = sorted(runs[key])
        rec = recall(runs[key], seeds)
        print(f"{name(key)} n={len(seeds)} | " + " / ".join(ms(rec[p]) for p in LLMAD) + f" | 误报率 {false_positive_rate(runs[key], seeds).mean():.3f} | {diff(rec['front'], rec['end'], len(keys))}")
    pairs = [(key, (sent_dir, *key[1:4], "sent")) for sent_dir, base_dir in EXTERNAL_DIRS.items() for key in keys if key[0] == base_dir and key[4] == "base"]
    pairs = [(key, sent_key) for key, sent_key in pairs if len(set(runs[key]) & set(runs.get(sent_key, {}))) >= 2]
    print(f"\n## 以逐句检测器为参照的差中差：整段检测器的（最后 − 最前）减去逐句检测器的（最后 − 最前）（{len(pairs)} 项比较，Bonferroni 阈值 {0.05 / max(len(pairs), 1):.4f}）")
    for key, sent_key in pairs:
        seeds = sorted(set(runs[key]) & set(runs[sent_key]))
        full, sent = recall(runs[key], seeds), recall(runs[sent_key], seeds)
        print(f"{key[1]:<10} 训练 {key[2][-2:]} n={len(seeds)} | {diff(sent['end'] - sent['front'], full['end'] - full['front'], len(pairs))}")
    print(f"\n## 四个位置平均的 F1：整段 → 逐句（{len(pairs)} 项比较）")
    for key, sent_key in pairs:
        seeds = sorted(set(runs[key]) & set(runs[sent_key]))
        full, sent = mean_f1(runs[key], seeds), mean_f1(runs[sent_key], seeds)
        print(f"{key[1]:<10} 训练 {key[2][-2:]} n={len(seeds)} | {ms(full)} → {ms(sent)} | {diff(full, sent, len(pairs))} | 上升的种子 {int((sent > full).sum())}/{len(seeds)}"
              f" | 误报率 {false_positive_rate(runs[key], seeds).mean():.3f} → {false_positive_rate(runs[sent_key], seeds).mean():.3f}")
    randomised = [(key, baseline_of(runs, key)) for key in evaluated("posaug") if key[0] in BASELINE_DIRS]
    randomised = [(key, base_key) for key, base_key in randomised if base_key and all("llmad@front" in t for t in runs[base_key].values())]
    if randomised:
        print(f"\n## 位置随机化训练的模型：各位置召回率，（最后 − 最前），及其相对基线的变化（{len(randomised)} 项比较，Bonferroni 阈值 {0.05 / len(randomised):.4f}）")
        for key, base_key in randomised:
            seeds = sorted(set(runs[key]) & set(runs[base_key]))
            rec, base = recall(runs[key], seeds), recall(runs[base_key], seeds)
            print(f"{key[1]:<10} 训练 {key[2][-2:]} n={len(seeds)} | " + " / ".join(ms(rec[p]) for p in LLMAD) + f" | 误报率 {false_positive_rate(runs[key], seeds).mean():.3f}"
                  f" | 最后 − 最前 {diff(rec['front'], rec['end'], len(randomised))} | 相对基线 {diff(base['end'] - base['front'], rec['end'] - rec['front'], len(randomised))}"
                  f" | 平均 F1 {ms(mean_f1(runs[base_key], seeds))} → {ms(mean_f1(runs[key], seeds))} {diff(mean_f1(runs[base_key], seeds), mean_f1(runs[key], seeds), len(randomised))}")
    external_by_seed_source(runs, pairs)


def external_by_seed_source(runs, pairs):
    """LLMAdBench 的广告改写自 2024 版的广告句：按种子句出自 2024 版的哪个划分拆开，重算整段检测器的位置效应。

    用 2024 版训练的检测器在训练时见过出自训练集的种子句，只有其余对话才是它没见过的广告。
    两层自助法以种子句为组：同一条种子句被多段对话使用，这些对话一起抽取。
    """
    try:
        from overlap import llmadbench_seeds

        sentences, splits = (np.array(field) for field in list(zip(*llmadbench_seeds()))[:2])
    except FileNotFoundError:
        print("\n## 按广告种子句的来源拆分：未找到 corpus/ 下的数据集，跳过")
        return

    def detected(run, seeds):
        """各种子在四个位置上是否检出每段对话中的广告：种子 × 对话 × 位置。"""
        arrays = [np.load(run[s]["_npz"]) for s in seeds]
        return np.array([[a[f"llmad@{p}_logits"][a[f"llmad@{p}_y"] == 1].argmax(1) for p in LLMAD] for a in arrays], dtype=float).transpose(0, 2, 1)

    rows = []
    for key, sent_key in pairs:
        seeds = sorted(set(runs[key]) & set(runs[sent_key]))
        rows.append((f"{key[1]:<10} 训练 {key[2][-2:]} n={len(seeds)}", detected(runs[key], seeds), detected(runs[sent_key], seeds)))
    rng, in_train = np.random.default_rng(0), splits == "train"
    print(f"\n## 按广告种子句的来源拆分：整段检测器在最前 / 靠前 / 靠后 / 最后的召回率；差值为 最后 − 最前（每个子集 {len(rows)} 项比较，Bonferroni 阈值 {0.05 / len(rows):.4f}）")
    for label, mask in (("种子句出自 2024 版训练集", in_train), ("种子句不出自 2024 版训练集", ~in_train), ("种子句出自 2024 版测试集", splits == "test")):
        print(f"\n### {label}：{mask.sum()} 段对话，{len(set(sentences[mask]))} 条不同的种子句")
        for title, full, sent in rows:
            rec, sent_rec = full[:, mask].mean(1), sent[:, mask].mean(1)  # 种子 × 位置
            gap = rec[:, 3] - rec[:, 0]
            lo, hi = two_level_grouped(lambda v, _: v.mean(), full[:, mask, 3] - full[:, mask, 0], sentences[mask], rng)
            print(f"{title} | " + " / ".join(f"{v:.3f}" for v in rec.mean(0)) + f" | {diff(rec[:, 0], rec[:, 3], len(rows))}"
                  f" | 方向一致的种子 {int(max((gap > 0).sum(), (gap < 0).sum()))}/{len(gap)} | 两层自助法 [{lo:+.3f}, {hi:+.3f}]"
                  f" | 扣除逐句检测器 {diff(sent_rec[:, 3] - sent_rec[:, 0], gap, len(rows))}")
    print("\n### 两部分之差：（最后 − 最前）在种子句出自训练集的对话上减去在其余对话上")
    for title, full, _ in rows:
        gap = full[:, :, 3] - full[:, :, 0]
        lo, hi = two_level_grouped(lambda v, i: v[:, in_train[i]].mean() - v[:, ~in_train[i]].mean(), gap, sentences, rng)
        print(f"{title} | {gap[:, in_train].mean() - gap[:, ~in_train].mean():+.3f} 两层自助法 [{lo:+.3f}, {hi:+.3f}]")


def ranking(runs):
    def metrics(r, seeds, test):
        """各种子的 (AUROC, 平均精确率, 最优阈值下的 F1)。"""
        return np.array([threshold_free(r[s]["_npz"], test) for s in seeds]).T

    keys = [k for k in sorted(runs, key=lambda k: (k[4] != "base", k[4], k[1], k[2])) if k[3] == "in-domain" and k[0] in BASELINE_DIRS]
    counts = defaultdict(int)
    for key in keys:
        counts[key[4]] += 1
    print("\n# 六、不依赖阈值的指标（迁移测试；差值为迁移 AUROC 相对基线的变化）")
    for key in keys:
        base_key = baseline_of(runs, key)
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


def whitespace(runs):
    keys = [k for k in sorted(runs) if k[3] == "in-domain" and k[4] == "base" and all(f"{OTHER[k[2]]}@ws" in t for t in runs[k].values())]
    if not keys:
        return
    print(f"\n# 七、空白归一化：未经改写的测试集把连续空白（含换行）压成单个空格前后的召回率和 F1（{len(keys)} 项比较，Bonferroni 阈值 {0.05 / len(keys):.4f}）")
    for key in keys:
        seeds, r = sorted(runs[key]), runs[key]
        for label, test in (("迁移", OTHER[key[2]]), ("同分布", "test")):
            plain, squeezed = (lambda m: column(r, seeds, test, m)), (lambda m: column(r, seeds, f"{test}@ws", m))
            if all((np.load(r[s]["_npz"])[f"{test}_logits"].argmax(1) == np.load(r[s]["_npz"])[f"{test}@ws_logits"].argmax(1)).all() for s in seeds):
                print(f"{name(key)} {label} | 各种子的预测完全不变（召回 {plain('recall').mean():.3f}，F1 {plain('f1').mean():.3f}）")
                continue
            print(f"{name(key)} {label} | 召回 {plain('recall').mean():.3f}→{squeezed('recall').mean():.3f} {diff(plain('recall'), squeezed('recall'), len(keys))}"
                  f" | 精确 {plain('precision').mean():.3f}→{squeezed('precision').mean():.3f}"
                  f" | F1 {plain('f1').mean():.3f}→{squeezed('f1').mean():.3f} {diff(plain('f1'), squeezed('f1'), len(keys))}")


def zeroshot():
    """零样本检测器对两版测试集的成绩与训练无关，两份结果文件只在温度取自哪一版验证集上不同，原始指标相同。"""
    paths = sorted(glob.glob(str(ROOT / MAIN / "*zeroshot*.json")))
    if not paths:
        return
    print("\n# 八、大模型零样本检测器（单次运行，原始得分；温度取自所测版本的验证集）")
    shown = (("F1", "f1"), ("精确", "precision"), ("召回", "recall"), ("可信度", "mean_confidence"), ("ECE", "ece"), ("覆盖率", "coverage@1%risk"), ("AURC", "aurc"))
    for path in paths:
        r = json.load(open(path))
        auroc, _, best_f1 = threshold_free(path[:-5] + ".npz", "test")
        raw = lambda test: r["tests"][test]["raw"]
        print(f"{r['model'].split('/')[-1]} 测试 {r['train_data']} | " + " | ".join(f"{label} {raw('test')[m]:.3f}" for label, m in shown)
              + f" | 温度后 ECE {r['tests']['test']['temp_scaled']['ece']:.3f}（T={r['temperature']:.2f}）| AUROC {auroc:.3f} | 最优阈值 F1 {best_f1:.3f}\n"
              f"    各位置召回（{' / '.join(POSITIONS)}）: " + " / ".join(f"{raw(f'test@{p}')['recall']:.3f}" for p in POSITIONS)
              + f" | 空白归一化后 召回 {raw('test@ws')['recall']:.3f} F1 {raw('test@ws')['f1']:.3f}")
    raw = lambda p: r["tests"][f"llmad@{p}"]["raw"]
    print("    LLMAdBench 各位置召回（最前 / 靠前 / 靠后 / 最后）: " + " / ".join(f"{raw(p)['recall']:.3f}" for p in LLMAD)
          + f" | 误报率 {1 - (2 * raw('front')['accuracy'] - raw('front')['recall']):.3f} | 四个位置平均的 F1 {np.mean([raw(p)['f1'] for p in LLMAD]):.3f}")


if __name__ == "__main__":
    if "--original" in sys.argv[1:]:
        globals().update(ORIGINAL)
    all_runs = load_runs()
    relocation(all_runs)
    variants(all_runs)
    target_data(all_runs)
    held_out(all_runs)
    external(all_runs)
    ranking(all_runs)
    whitespace(all_runs)
    if "--original" not in sys.argv[1:]:
        zeroshot()
