#!/usr/bin/env python3
"""训练广告检测器并评估可信度质量：同分布 + 留一偏移，温度缩放前后各算一遍。

  python run.py --data data/wgna25 --model lr                       # TF-IDF + 逻辑回归（校准参照）
  python run.py --data data/wgna25 --model sentence-transformers/all-MiniLM-L6-v2
  加 --shift llm 做"留一个广告生成模型"的偏移实验；可选 llm / prompt_type / search_engine / meta_topic

结果写入 results/<模型>__<条件>.json，logits 写入同名 .npz 以便之后重算指标。
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

import sys
from pathlib import Path as _Path

# 用 python -I 运行时解释器不会自动加入脚本目录，这里显式加入，保证只从本目录导入自己的模块
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np

from data import (SHIFT_KEYS, augment_position, hold_out, load_llmadbench, load_metadata, load_split, relocated,
                  sentence_records, values_of)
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


def fit_predict_encoder(model_name, train, evals, seed, epochs, batch_size, lr, max_len, label_smoothing=0.0, eval_batch_size=None,
                        standard_recipe=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    fraction = os.environ.get("ADCAL_GPU_FRACTION")  # 同一张显卡上并行跑多路时，限制每个进程可占用的显存比例
    if fraction and device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    def batches(rows, shuffle, size=batch_size):
        order = np.random.default_rng(seed).permutation(len(rows)) if shuffle else np.arange(len(rows))
        for start in range(0, len(rows), size):
            chunk = [rows[i] for i in order[start:start + size]]
            enc = tokenizer([r["text"] for r in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            yield enc.to(device), torch.tensor([r["label"] for r in chunk], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = None
    if standard_recipe:  # 常见的微调设置：前 10% 步线性预热，之后线性衰减到 0，梯度范数裁剪到 1
        total = epochs * -(-len(train) // batch_size)
        warmup = max(1, total // 10)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: (step + 1) / warmup if step < warmup else max(0.0, (total - step) / max(1, total - warmup)))
    for epoch in range(epochs):
        model.train()
        for step, (enc, y) in enumerate(batches(train, shuffle=True)):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y, label_smoothing=label_smoothing)
            loss.backward()
            if scheduler is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)

    model.eval()
    outputs = []
    with torch.no_grad():
        for rows in evals:
            outputs.append(np.concatenate([model(**enc).logits.float().cpu().numpy() for enc, _ in batches(rows, shuffle=False, size=eval_batch_size or batch_size)]))
    return outputs


def run_condition(name, train, val, tests, args):
    """tests：{测试集名: 记录列表}。温度只在验证集上拟合，再原样用于所有测试集。"""
    eval_sets = [val, *tests.values()]
    if args.sentence_level:
        logits, train = fit_predict_sentences(train, eval_sets, args)
    elif args.model == "lr":
        logits = fit_predict_lr(train, eval_sets, args.seed)
    else:
        logits = fit_predict_encoder(args.model, train, eval_sets, args.seed, args.epochs, args.batch_size, args.lr, args.max_len, args.label_smoothing,
                                     standard_recipe=args.standard_recipe)

    labels = [np.array([r["label"] for r in rows]) for rows in eval_sets]
    temperature = fit_temperature(logits[0], labels[0])
    result = {"model": args.model, "condition": name, "seed": args.seed, "n_train": len(train), "temperature": temperature, "tests": {}}
    arrays = {"val_logits": logits[0], "val_y": labels[0]}
    for test_name, test_logits, y in zip(tests, logits[1:], labels[1:]):
        result["tests"][test_name] = {"raw": summarize(test_logits, y), "temp_scaled": summarize(test_logits, y, temperature)}
        arrays[f"{test_name}_logits"], arrays[f"{test_name}_y"] = test_logits, y

    out = ROOT / args.results_dir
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


def fit_predict_sentences(train, eval_sets, args):
    """逐句检测：模型只看单个句子，回答的得分取各句中"是广告"把握最大的那一句。

    模型看不到句子在回答中的位置，因此从构造上不可能利用位置。返回回答级 logits 与实际使用的句子级训练集。
    """
    sentences = sentence_records(train, args.max_negatives, args.seed)
    flat = [sentence_records(rows) for rows in eval_sets]
    if args.model == "lr":
        outputs = fit_predict_lr(sentences, flat, args.seed)
    else:
        outputs = fit_predict_encoder(args.model, sentences, flat, args.seed, args.epochs, args.batch_size, args.lr,
                                      min(args.max_len, SENTENCE_MAX_LEN), args.label_smoothing, eval_batch_size=4 * args.batch_size,
                                      standard_recipe=args.standard_recipe)
    logits = []
    for rows, sents, out in zip(eval_sets, flat, outputs):
        best = np.full(len(rows), -1)
        for i, sent in enumerate(sents):  # 每条回答取广告得分与非广告得分之差最大的句子
            j = sent["doc"]
            if best[j] < 0 or out[i, 1] - out[i, 0] > out[best[j], 1] - out[best[j], 0]:
                best[j] = i
        logits.append(out[best])
    return logits, sentences


def variant(args):
    """训练方式的标签：base，或 posaug（位置增强）、ls0.1（标签平滑）、sent（逐句检测）、shotK（加入 K 条目标数据）、onlyK（只用这 K 条目标数据）、epN（训练轮数不是默认值）、std（带预热的常见微调设置）及其组合。"""
    parts = (["sent"] if args.sentence_level else []) + (["posaug"] if args.augment_position else [])
    parts += [f"ls{args.label_smoothing}"] if args.label_smoothing else []
    parts += [f"{'only' if args.target_only else 'shot'}{args.target_shots}"] if args.target_shots else []
    parts += [f"ep{args.epochs}"] if args.epochs != DEFAULT_EPOCHS else []
    parts += ["std"] if args.standard_recipe else []
    return "+".join(parts) or "base"


DEFAULT_EPOCHS = 2
SENTENCE_MAX_LEN = 128  # 逐句检测时单句的最大词元数
RELOCATIONS = {"orig": None, "0.0": 0.0, "0.5": 0.5, "1.0": 1.0}  # 对照（插回原位）与开头 / 中间 / 结尾


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="lr")
    ap.add_argument("--shift", choices=SHIFT_KEYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--extra-test", action="append", default=[], metavar="名称=目录", help="额外的跨数据集测试集，可重复")
    ap.add_argument("--relocate", action="store_true", help="额外评估把广告句挪到不同位置的干预测试集")
    ap.add_argument("--augment-position", action="store_true", help="训练时把广告句挪到随机位置")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--sentence-level", action="store_true", help="逐句检测：按句训练和预测，回答得分取各句最大值")
    ap.add_argument("--max-negatives", type=int, default=3, help="逐句训练时每条回答保留的非广告句数")
    ap.add_argument("--target-shots", type=int, default=0, help="往训练集里加入多少条目标数据（取自 --target-data 的训练划分）")
    ap.add_argument("--target-data", help="目标数据目录，配合 --target-shots 使用")
    ap.add_argument("--target-only", action="store_true", help="对照：只用 --target-shots 抽出的那些目标数据训练，不用原训练集")
    ap.add_argument("--standard-recipe", action="store_true", help="学习率线性预热加线性衰减，并做梯度裁剪")
    ap.add_argument("--results-dir", default="results", help="结果写入的目录（相对本脚本所在目录）")
    ap.add_argument("--limit", type=int, help="只取每个划分的前 N 条，用于快速试跑")
    args = ap.parse_args()
    if args.target_only and not args.target_shots:
        ap.error("--target-only 需要同时给出 --target-shots")

    meta = load_metadata(args.data)
    train, val, test = (load_split(args.data, s, meta)[: args.limit] for s in ("train", "validation", "test"))

    if args.shift is None:
        tests, external = {"test": test}, {}
        for spec in args.extra_test:  # 跨数据集：只用另一份数据的测试划分做评估，不参与训练和温度拟合
            name, path = spec.split("=", 1)
            if (Path(path) / "Unlabeled.parquet").exists():  # LLMAdBench：广告位置由数据集作者安排，不做剪贴干预
                external.update({f"{name}@{pos}": rows[: args.limit] for pos, rows in load_llmadbench(path).items()})
            else:
                tests[name] = load_split(path, "test")[: args.limit]
        if args.relocate:
            for name, rows in list(tests.items()):
                tests.update({f"{name}@{tag}": relocated(rows, frac) for tag, frac in RELOCATIONS.items()})
        tests.update(external)
        if args.augment_position:
            train = augment_position(train, args.seed)
        if args.target_shots:  # 少量目标数据：从目标版本的训练划分随机抽取，不接触其测试集
            shots = random.Random(args.seed).sample(load_split(args.target_data, "train"), args.target_shots)
            train = shots if args.target_only else train + shots  # 同一种子下两种做法抽到的是同一批目标数据
        run_condition("in-domain", train, val, tests, args)
        return
    for value in values_of(train, args.shift):
        shifted = hold_out(test, args.shift, value, keep_held_out=True)
        if not any(r["label"] for r in shifted):
            continue
        tests = {"seen": hold_out(test, args.shift, value, keep_held_out=False), "held_out": shifted}
        if args.relocate:  # 被留出的那一类广告挪到不同位置后还能否检出
            tests.update({f"held_out@{tag}": relocated(shifted, frac) for tag, frac in RELOCATIONS.items()})
        run_condition(
            f"{args.shift}={value}",
            hold_out(train, args.shift, value, keep_held_out=False),
            hold_out(val, args.shift, value, keep_held_out=False),
            tests,
            args,
        )


if __name__ == "__main__":
    main()
