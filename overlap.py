#!/usr/bin/env python3
"""检查各份数据之间有没有相同的查询或回答：一份数据的测试集对另一份数据的训练集与验证集，两个方向都查；
另查外部数据 LLMAdBench 与两版数据的训练集、验证集。

比较前统一转成小写并把连续空白压成一个空格，只找完全相同的文本，不找近似重复。
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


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


if __name__ == "__main__":
    fit = {name: wgna(name, ("train", "validation")) for name in ("wgna24", "wgna25")}
    test = {name: wgna(name, ("test",)) for name in ("wgna24", "wgna25")}
    report("2024 版测试集", test["wgna24"], "2025 版训练集与验证集", fit["wgna25"])
    report("2025 版测试集", test["wgna25"], "2024 版训练集与验证集", fit["wgna24"])
    report("2024 版测试集", test["wgna24"], "2025 版测试集", test["wgna25"])
    external = llmadbench()
    for name in ("wgna24", "wgna25"):
        report("LLMAdBench", external, f"20{name[-2:]} 版训练集与验证集", fit[name])
