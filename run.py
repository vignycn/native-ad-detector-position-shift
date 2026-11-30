#!/usr/bin/env python3
"""训练广告检测器并评估可信度质量：同分布 + 留一偏移，温度缩放前后各算一遍。

  python run.py --data data/wgna25 --model lr                       # TF-IDF + 逻辑回归（校准参照）
  python run.py --data data/wgna25 --model sentence-transformers/all-MiniLM-L6-v2
  加 --shift llm 做"留一个广告生成模型"的偏移实验；可选 llm / prompt_type / search_engine / meta_topic

结果写入 results/<模型>__<条件>.json，logits 写入同名 .npz 以便之后重算指标。
"""
import argparse
import json
import re
from pathlib import Path

import sys
from pathlib import Path as _Path

# 用 python -I 运行时解释器不会自动加入脚本目录，这里显式加入，保证只从本目录导入自己的模块
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np

from data import SHIFT_KEYS, augment_position, hold_out, load_metadata, load_split, relocated, values_of
from metrics import fit_temperature, summarize

ROOT = Path(__file__).resolve().parent


def fit_predict_lr(train, evals, seed):
    """TF-IDF 设置沿用 Fonseca 等（ACL 2026）：去停用词、保留至少出现在两篇文档中的特征、L2 归一化。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(stop_words="english", min_df=2, norm="l2")
    x = vectorizer.fit_transform([r["text"] for r in train])
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(x, [r["label"] for r in train])
    return [clf.predict_log_proba(vectorizer.transform([r["text"] for r in rows])) for rows in evals]


def fit_predict_encoder(model_name, train, evals, seed, epochs, batch_size, lr, max_len, label_smoothing=0.0):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    def batches(rows, shuffle):
        order = np.random.default_rng(seed).permutation(len(rows)) if shuffle else np.arange(len(rows))
        for start in range(0, len(rows), batch_size):
            chunk = [rows[i] for i in order[start:start + batch_size]]
            enc = tokenizer([r["text"] for r in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            yield enc.to(device), torch.tensor([r["label"] for r in chunk], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        for step, (enc, y) in enumerate(batches(train, shuffle=True)):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y, label_smoothing=label_smoothing)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)

    model.eval()
    outputs = []
    with torch.no_grad():
        for rows in evals:
            outputs.append(np.concatenate([model(**enc).logits.float().cpu().numpy() for enc, _ in batches(rows, shuffle=False)]))
    return outputs


def run_condition(name, train, val, tests, args):
    """tests：{测试集名: 记录列表}。温度只在验证集上拟合，再原样用于所有测试集。"""
    eval_sets = [val, *tests.values()]
    if args.model == "lr":
        logits = fit_predict_lr(train, eval_sets, args.seed)
    else:
        logits = fit_predict_encoder(args.model, train, eval_sets, args.seed, args.epochs, args.batch_size, args.lr, args.max_len, args.label_smoothing)

    labels = [np.array([r["label"] for r in rows]) for rows in eval_sets]
    temperature = fit_temperature(logits[0], labels[0])
    result = {"model": args.model, "condition": name, "seed": args.seed, "n_train": len(train), "temperature": temperature, "tests": {}}
    arrays = {"val_logits": logits[0], "val_y": labels[0]}
    for test_name, test_logits, y in zip(tests, logits[1:], labels[1:]):
        result["tests"][test_name] = {"raw": summarize(test_logits, y), "temp_scaled": summarize(test_logits, y, temperature)}
        arrays[f"{test_name}_logits"], arrays[f"{test_name}_y"] = test_logits, y

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    result["train_data"] = Path(args.data).name
    result["variant"] = variant(args)
    suffix = "" if result["variant"] == "base" else f"__{result['variant']}"
    stem = re.sub(r"[^A-Za-z0-9.]+", "-", f"{args.model}__{result['train_data']}__{name}{suffix}__s{args.seed}")
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / f"{stem}.npz", **arrays)
    for test_name, m in result["tests"].items():
        print(f"[{name}] {test_name:<9} n={m['raw']['n']:<5} F1 {m['raw']['f1']:.3f} 召回 {m['raw']['recall']:.3f}  ECE {m['raw']['ece']:.3f}→{m['temp_scaled']['ece']:.3f}  "
              f"BBS {m['raw']['bbs']:.3f}→{m['temp_scaled']['bbs']:.3f}  T={temperature:.2f}")
    return result


def variant(args):
    """训练方式的标签：base，或 posaug（位置增强）、ls0.1（标签平滑）及其组合。"""
    parts = (["posaug"] if args.augment_position else []) + ([f"ls{args.label_smoothing}"] if args.label_smoothing else [])
    return "+".join(parts) or "base"


RELOCATIONS = {"orig": None, "0.0": 0.0, "0.5": 0.5, "1.0": 1.0}  # 对照（插回原位）与开头 / 中间 / 结尾


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="lr")
    ap.add_argument("--shift", choices=SHIFT_KEYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--extra-test", action="append", default=[], metavar="名称=目录", help="额外的跨数据集测试集，可重复")
    ap.add_argument("--relocate", action="store_true", help="额外评估把广告句挪到不同位置的干预测试集")
    ap.add_argument("--augment-position", action="store_true", help="训练时把广告句挪到随机位置")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--limit", type=int, help="只取每个划分的前 N 条，用于快速试跑")
    args = ap.parse_args()

    meta = load_metadata(args.data)
    train, val, test = (load_split(args.data, s, meta)[: args.limit] for s in ("train", "validation", "test"))

    if args.shift is None:
        tests = {"test": test}
        for spec in args.extra_test:  # 跨数据集：只用另一份数据的测试划分做评估，不参与训练和温度拟合
            name, path = spec.split("=", 1)
            tests[name] = load_split(path, "test")[: args.limit]
        if args.relocate:
            for name, rows in list(tests.items()):
                tests.update({f"{name}@{tag}": relocated(rows, frac) for tag, frac in RELOCATIONS.items()})
        if args.augment_position:
            train = augment_position(train, args.seed)
        run_condition("in-domain", train, val, tests, args)
        return
    for value in values_of(train, args.shift):
        shifted = hold_out(test, args.shift, value, keep_held_out=True)
        if not any(r["label"] for r in shifted):
            continue
        run_condition(
            f"{args.shift}={value}",
            hold_out(train, args.shift, value, keep_held_out=False),
            hold_out(val, args.shift, value, keep_held_out=False),
            {"seen": hold_out(test, args.shift, value, keep_held_out=False), "held_out": shifted},
            args,
        )


if __name__ == "__main__":
    main()
