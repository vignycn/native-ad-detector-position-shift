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

from data import (SHIFT_KEYS, augment_position, collapsed, hold_out, load_llmadbench, load_metadata, load_split, relocated,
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
                        standard_recipe=False, continuations=()):
    """返回 (各评估集的 logits, 各项继续训练之后的 logits)。

    continuations：[(继续训练用的样本, 轮数, 评估集列表)]。每一项都从主训练结束时的权重出发继续训练，再评估，互不影响。
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    fraction = os.environ.get("ADCAL_GPU_FRACTION")  # 同一张显卡上并行跑多路时，限制每个进程可占用的显存比例
    if fraction and device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # 统一转成单精度：DeBERTa-v3 的权重文件以半精度保存，新版 transformers 会原样加载；半精度下 AdamW 的 eps 下溢为 0，第一步更新就得到 NaN
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).float().to(device)

    def batches(rows, shuffle, size=batch_size):
        order = np.random.default_rng(seed).permutation(len(rows)) if shuffle else np.arange(len(rows))
        for start in range(0, len(rows), size):
            chunk = [rows[i] for i in order[start:start + size]]
            enc = tokenizer([r["text"] for r in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            yield enc.to(device), torch.tensor([r["label"] for r in chunk], device=device)

    def train_on(rows, n_epochs):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = None
        if standard_recipe:  # 常见的微调设置：前 10% 步线性预热，之后线性衰减到 0，梯度范数裁剪到 1
            total = n_epochs * -(-len(rows) // batch_size)
            warmup = max(1, total // 10)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: (step + 1) / warmup if step < warmup else max(0.0, (total - step) / max(1, total - warmup)))
        for epoch in range(n_epochs):
            model.train()
            for step, (enc, y) in enumerate(batches(rows, shuffle=True)):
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
                    if not torch.isfinite(loss):  # 训练发散时立即中止，不把显卡时间耗在无效的运行上
                        raise RuntimeError("损失不是有限值，训练发散")

    def predict(sets):
        """各评估集里相同的文本只算一次（位置干预的各个测试集共用同一批无广告样本），按长度排序以减少填充。"""
        texts = sorted({r["text"] for rows in sets for r in rows}, key=len)
        model.eval()
        with torch.no_grad():
            logits = np.concatenate([model(**enc).logits.float().cpu().numpy()
                                     for enc, _ in batches([{"text": text, "label": 0} for text in texts], shuffle=False, size=eval_batch_size or 4 * batch_size)])
        index = {text: i for i, text in enumerate(texts)}
        return [logits[[index[r["text"]] for r in rows]] for rows in sets]

    train_on(train, epochs)
    outputs, continued = predict(evals), []
    if continuations:
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        for rows, n_epochs, sets in continuations:
            model.load_state_dict(state)
            train_on(rows, n_epochs)
            continued.append(predict(sets))
    return outputs, continued


def result_path(args, name, label):
    suffix = "" if label == "base" else f"__{label}"
    stem = re.sub(r"[^A-Za-z0-9.]+", "-", f"{args.model}__{Path(args.data).name}__{name}{suffix}__s{args.seed}")
    return ROOT / args.results_dir / f"{stem}.json"


def continued_label(args, label):
    return label if variant(args) == "base" else f"{label}+{variant(args)}"


def save_result(name, label, n_train, logits, eval_sets, test_names, args):
    """eval_sets 的第一个是验证集，其余与 test_names 一一对应。温度只在验证集上拟合，再原样用于所有测试集。"""
    labels = [np.array([r["label"] for r in rows]) for rows in eval_sets]
    temperature = fit_temperature(logits[0], labels[0])
    result = {"model": args.model, "condition": name, "seed": args.seed, "n_train": n_train, "temperature": temperature, "tests": {},
              "train_data": Path(args.data).name, "variant": label}
    arrays = {"val_logits": logits[0], "val_y": labels[0]}
    for test_name, test_logits, y in zip(test_names, logits[1:], labels[1:]):
        result["tests"][test_name] = {"raw": summarize(test_logits, y), "temp_scaled": summarize(test_logits, y, temperature)}
        arrays[f"{test_name}_logits"], arrays[f"{test_name}_y"] = test_logits, y

    path = result_path(args, name, label)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    tag = name if label == variant(args) else f"{name}|{label}"
    for test_name, m in result["tests"].items():
        print(f"[{tag}] {test_name:<9} n={m['raw']['n']:<5} F1 {m['raw']['f1']:.3f} 召回 {m['raw']['recall']:.3f}  ECE {m['raw']['ece']:.3f}→{m['temp_scaled']['ece']:.3f}  "
              f"BBS {m['raw']['bbs']:.3f}→{m['temp_scaled']['bbs']:.3f}  T={temperature:.2f}")
    return result


def run_condition(name, train, val, tests, args, continuations=()):
    """tests：{测试集名: 记录列表}。continuations：[(标签, 继续训练用的样本, 轮数, {测试集名: 记录列表})]，只对整段编码器有效。"""
    eval_sets, continued = [val, *tests.values()], []
    if args.sentence_level:
        logits, train = fit_predict_sentences(train, eval_sets, args)
    elif args.model == "lr":
        logits = fit_predict_lr(train, eval_sets, args.seed)
    else:
        logits, continued = fit_predict_encoder(args.model, train, eval_sets, args.seed, args.epochs, args.batch_size, args.lr, args.max_len, args.label_smoothing,
                                                standard_recipe=args.standard_recipe,
                                                continuations=[(rows, epochs, [val, *sets.values()]) for _, rows, epochs, sets in continuations])
    result = save_result(name, variant(args), len(train), logits, eval_sets, list(tests), args)
    for (label, rows, _, sets), continued_logits in zip(continuations, continued):
        save_result(name, continued_label(args, label), len(rows), continued_logits, [val, *sets.values()], list(sets), args)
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
        outputs, _ = fit_predict_encoder(args.model, sentences, flat, args.seed, args.epochs, args.batch_size, args.lr,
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
    """训练方式的标签：base，或 posaug（位置增强）、ls0.1（标签平滑）、sent（逐句检测）、shotK（加入 K 条目标数据）、onlyK（只用这 K 条目标数据）、
    epN（训练轮数不是默认值）、ws（训练和测试文本的空白都压成单个空格）、std（带预热的常见微调设置）及其组合。
    先在源数据上训练、再在 K 条目标数据上继续训练的结果另存，标签为 seqK+epN 加上主训练的标签。"""
    parts = (["sent"] if args.sentence_level else []) + (["posaug"] if args.augment_position else [])
    parts += [f"ls{args.label_smoothing}"] if args.label_smoothing else []
    parts += [f"{'only' if args.target_only else 'shot'}{args.target_shots}"] if args.target_shots else []
    parts += [f"ep{args.epochs}"] if args.epochs != DEFAULT_EPOCHS else []
    parts += ["ws"] if args.collapse_whitespace else []
    parts += ["std"] if args.standard_recipe else []
    return "+".join(parts) or "base"


DEFAULT_EPOCHS = 2
SENTENCE_MAX_LEN = 128  # 逐句检测时单句的最大词元数
RELOCATIONS = {"orig": None, "0.0": 0.0, "0.25": 0.25, "0.5": 0.5, "0.75": 0.75, "1.0": 1.0}  # 对照（插回原位）与五个相对位置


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
    ap.add_argument("--then-target-shots", type=int, nargs="*", default=[], metavar="K",
                    help="主训练结束后，各自从同一份权重出发，在 K 条目标数据上继续训练并另存结果（可给多个 K）")
    ap.add_argument("--then-epochs", type=int, default=10, help="继续训练的轮数")
    ap.add_argument("--collapse-whitespace", action="store_true", help="把训练、验证和测试文本里的连续空白（含换行）都压成单个空格")
    ap.add_argument("--standard-recipe", action="store_true", help="学习率线性预热加线性衰减，并做梯度裁剪")
    ap.add_argument("--results-dir", default="results", help="结果写入的目录（相对本脚本所在目录）")
    ap.add_argument("--limit", type=int, help="只取每个划分的前 N 条，用于快速试跑")
    ap.add_argument("--skip-existing", action="store_true", help="结果文件已存在时直接跳过，便于队列中断后续跑")
    args = ap.parse_args()
    if args.target_only and not args.target_shots:
        ap.error("--target-only 需要同时给出 --target-shots")
    if args.then_target_shots and (args.sentence_level or args.model == "lr" or args.shift or not args.target_data):
        ap.error("--then-target-shots 只用于整段编码器的跨数据集实验，并需要 --target-data")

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
                tests[f"{name}@ws"] = collapsed(rows)  # 未经改写的测试集，只把空白压成单个空格
        tests.update(external)
        if args.augment_position:
            train = augment_position(train, args.seed)
        if args.target_shots:  # 少量目标数据：从目标版本的训练划分随机抽取，不接触其测试集
            shots = random.Random(args.seed).sample(load_split(args.target_data, "train"), args.target_shots)
            train = shots if args.target_only else train + shots  # 同一种子下两种做法抽到的是同一批目标数据
        continuations = []
        if args.then_target_shots:  # 与 --target-shots 用同样的抽样，同一种子、同一个 K 抽到的是同一批目标数据
            pool, plain = load_split(args.target_data, "train"), {name: rows for name, rows in tests.items() if "@" not in name}
            continuations = [(f"seq{k}+ep{args.then_epochs}", random.Random(args.seed).sample(pool, k), args.then_epochs, plain) for k in args.then_target_shots]
        if args.collapse_whitespace:
            train, val, tests = collapsed(train), collapsed(val), {name: collapsed(rows) for name, rows in tests.items()}
            continuations = [(label, collapsed(rows), epochs, {name: collapsed(r) for name, r in sets.items()}) for label, rows, epochs, sets in continuations]
        expected = [variant(args), *(continued_label(args, label) for label, *_ in continuations)]
        if args.skip_existing and all(result_path(args, "in-domain", label).exists() for label in expected):
            print("[in-domain] 结果已存在，跳过")
            return
        run_condition("in-domain", train, val, tests, args, continuations)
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
