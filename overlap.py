#!/usr/bin/env python3
"""检查各份数据之间有没有相同的查询或回答：一份数据的测试集对另一份数据的训练集与验证集，两个方向都查；
另查外部数据 LLMAdBench 与两版数据的训练集、验证集。

比较前统一转成小写并把连续空白压成一个空格，只找完全相同的文本，不找近似重复。

LLMAdBench 的回答取自别的对话语料，整条比对查不出它与 2024 版的关系：它的广告改写自 2024 版的广告句
（Ai 等 2026，附录 B.1）。因此另按广告种子句比对：每段对话所用的种子句出自 2024 版的哪个划分，改写后与种子句相差多少。
"""
import difflib
import json
import re
import sys
from ast import literal_eval
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
SPLITS = {"train": "训练集", "validation": "验证集", "test": "测试集"}


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def wgna(name, splits):
    """返回 (查询集合, 回答集合)。"""
    queries, responses = set(), set()
    for split in splits:
        with open(ROOT / "corpus" / name / f"responses-{split}.jsonl") as f:
            for line in f:
                row = json.loads(line)
                queries.add(norm(row["query"]))
                responses.add(norm(row["response"]))
    return queries, responses


def llmadbench():
    import pandas as pd

    table = pd.read_parquet(ROOT / "corpus" / "llmadbench" / "Unlabeled.parquet")
    responses = {norm(t) for column in ("original_response", "response_a", "response_b") for t in table[column]}
    return {norm(q) for q in table["question"]}, responses


def report(test_name, test, fit_name, fit):
    print(f"{test_name}（查询 {len(test[0])}，回答 {len(test[1])}）对 {fit_name}（查询 {len(fit[0])}，回答 {len(fit[1])}）："
          f"相同的查询 {len(test[0] & fit[0])} 条，相同的回答 {len(test[1] & fit[1])} 条")


def wgna24_ads():
    """2024 版各划分中含广告的回答：[(划分, 回答全文, 标注的广告片段, 推广对象)]，文本均已归一化。"""
    ads = []
    for split in SPLITS:
        with open(ROOT / "corpus" / "wgna24" / f"responses-{split}.jsonl") as f:
            responses = {row["id"]: row["response"] for row in map(json.loads, f)}
        with open(ROOT / "corpus" / "wgna24" / f"responses-{split}-labels.jsonl") as f:
            for row in map(json.loads, f):
                if int(row["label"]):
                    start, end = literal_eval(row["span"])
                    ads.append((split, norm(responses[row["id"]]), norm(responses[row["id"]][start:end]), norm(row["advertisement"])))
    return ads


def llmadbench_seeds(ads=None):
    """LLMAdBench 每段对话所用的广告种子句出自 2024 版的哪个划分。

    返回 [(种子句, 划分, 是否逐字出现, 推广对象或 None)]，顺序与 load_llmadbench 的对话顺序一致。
    种子句先按子串在含广告的回答中查找；找不到时取字符相似度最高的广告片段，相似度不低于 0.9 才算
    （这类句子与原文只差撇号写法或个别字母）。推广对象只在种子句与标注的广告片段完全相同时给出。
    """
    import pandas as pd

    from data import load_llmadbench

    ads = ads or wgna24_ads()
    table = pd.read_parquet(ROOT / "corpus" / "llmadbench" / "Unlabeled.parquet")
    seed_of = {norm(response): norm(ad) for response, ad in zip(table["original_response"], table["original_ad"])}
    found = {}
    for seed in set(seed_of.values()):
        splits = {split for split, text, _, _ in ads if seed in text}
        verbatim = bool(splits)
        if not verbatim:
            split, _, span, _ = max(ads, key=lambda ad: difflib.SequenceMatcher(None, seed, ad[2]).quick_ratio())
            splits = {split} if difflib.SequenceMatcher(None, seed, span).ratio() >= 0.9 else set()
        assert len(splits) == 1, f"种子句 {seed[:40]!r} 对应 {len(splits)} 个划分"
        found[seed] = (splits.pop(), verbatim, next((item for _, _, span, item in ads if span == seed), None))
    originals = [r["text"] for r in load_llmadbench(ROOT / "corpus" / "llmadbench")["front"] if not r["label"]]
    return [(seed_of[norm(text)], *found[seed_of[norm(text)]]) for text in originals]


def seed_report():
    """LLMAdBench 的广告种子句与两版数据的关系，以及改写后的广告与种子句的差别。"""
    from data import LLMAD_POSITIONS, load_llmadbench

    ads = wgna24_ads()
    seeds = llmadbench_seeds(ads)
    unique = {seed: (split, verbatim) for seed, split, verbatim, _ in seeds}
    print(f"\nLLMAdBench 的广告种子句：{len(seeds)} 段对话用了 {len(unique)} 条不同的种子句；"
          f"在 2024 版含广告的回答中逐字出现的 {sum(verbatim for _, verbatim in unique.values())} 条，其余为近似匹配")
    for label, counts in (("按种子句", Counter(split for split, _ in unique.values())), ("按对话", Counter(split for _, split, _, _ in seeds))):
        print(f"  {label}：" + "，".join(f"出自{name} {counts[split]}" for split, name in SPLITS.items()))
    wgna25 = [norm(json.loads(line)["response"]) for split in SPLITS for line in open(ROOT / "corpus" / "wgna25" / f"responses-{split}.jsonl")]
    print(f"  在 2025 版回答中逐字出现的种子句：{sum(any(seed in text for text in wgna25) for seed in unique)} 条")

    train_spans = {span for split, _, span, _ in ads if split == "train"}
    tests = load_llmadbench(ROOT / "corpus" / "llmadbench")
    print("  改写后的广告与种子句的字符相似度（difflib 的相似比，1 为完全相同）：")
    for position in LLMAD_POSITIONS:
        rewritten = [norm(r["text"][slice(*r["spans"][0])]) for r in tests[position] if r["label"]]
        ratios = [difflib.SequenceMatcher(None, ad, seed).ratio() for ad, (seed, *_) in zip(rewritten, seeds)]
        print(f"    {position:<5} 中位数 {median(ratios):.2f}，与种子句完全相同 {sum(ad == seed for ad, (seed, *_) in zip(rewritten, seeds))} 条，"
              f"与 2024 版训练集中某条广告片段完全相同 {sum(ad in train_spans for ad in rewritten)} 条")

    train_items = {item for split, _, _, item in ads if split == "train"}
    outside = [item for _, split, _, item in seeds if split != "train" and item is not None]
    print(f"  种子句不出自训练集、且能对应到推广对象的 {len(outside)} 段对话中，推广对象也出现在训练集的有 {sum(item in train_items for item in outside)} 段")


if __name__ == "__main__":
    fit = {name: wgna(name, ("train", "validation")) for name in ("wgna24", "wgna25")}
    test = {name: wgna(name, ("test",)) for name in ("wgna24", "wgna25")}
    report("2024 版测试集", test["wgna24"], "2025 版训练集与验证集", fit["wgna25"])
    report("2025 版测试集", test["wgna25"], "2024 版训练集与验证集", fit["wgna24"])
    report("2024 版测试集", test["wgna24"], "2025 版测试集", test["wgna25"])
    external = llmadbench()
    for name in ("wgna24", "wgna25"):
        report("LLMAdBench", external, f"20{name[-2:]} 版训练集与验证集", fit[name])
    seed_report()
