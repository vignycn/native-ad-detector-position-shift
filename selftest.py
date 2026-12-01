#!/usr/bin/env python3
"""自检：用已知答案的合成数据验证指标与数据划分，再用假数据把逻辑回归流水线端到端跑通。"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import softmax

from data import hold_out, load_split
from metrics import aurc, balanced_brier, brier, coverage_at_risk, ece, fit_temperature

rng = np.random.default_rng(0)
N = 20000


def check(name, ok, detail):
    print(f"{'通过' if ok else '失败'}  {name}：{detail}")
    return ok


def test_metrics():
    results = []
    # 1) 完全校准：标签按模型给出的概率抽样 → ECE 应接近 0
    logits = rng.normal(0, 2, (N, 2))
    probs = softmax(logits, axis=1)
    y = (rng.random(N) < probs[:, 1]).astype(int)
    results.append(check("校准良好时 ECE≈0", ece(probs, y) < 0.02, f"ECE={ece(probs, y):.4f}"))

    # 2) 把 logits 放大 3 倍 → 过度自信，ECE 明显变大，温度缩放应找回 T≈3
    sharp = softmax(logits * 3, axis=1)
    t = fit_temperature(logits * 3, y)
    results.append(check("过度自信时 ECE 变大", ece(sharp, y) > 0.1, f"ECE={ece(sharp, y):.4f}"))
    results.append(check("温度缩放找回 T≈3", abs(t - 3) < 0.15, f"T={t:.3f}"))

    # 3) 高准确率 + 错误样本同样高可信：Brier 很小，BBS 应远大于 Brier（ACL 2026 的核心现象）
    y3 = rng.integers(0, 2, N)
    pred = np.where(rng.random(N) < 0.98, y3, 1 - y3)
    conf = rng.uniform(0.95, 1.0, N)
    p3 = np.where(pred[:, None] == np.arange(2), conf[:, None], 1 - conf[:, None])
    b, bb = brier(p3, y3), balanced_brier(p3, y3)
    results.append(check("高准确率下 BBS 揭示被掩盖的失准", b < 0.05 and bb > 0.8, f"Brier={b:.3f} BBS={bb:.3f}"))

    # 4) 手算小例子：可信度 [0.9,0.8,0.7,0.6]，对错 [对,对,错,对]
    p4 = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
    y4 = np.array([1, 1, 0, 1])
    results.append(check("AURC 手算", abs(aurc(p4, y4) - (0 + 0 + 1 / 3 + 1 / 4) / 4) < 1e-9, f"{aurc(p4, y4):.4f}"))
    results.append(check("零风险覆盖率手算", coverage_at_risk(p4, y4, 0.0) == 0.5, f"{coverage_at_risk(p4, y4, 0.0)}"))
    return all(results)


def write_fake_dataset(root):
    """按真实数据集的文件名与字段造一份小数据：广告样本含明显的推销词，并带 llm 元数据。"""
    meta = {}
    for split, n in (("train", 400), ("validation", 100), ("test", 200)):
        rows, labels = [], []
        for i in range(n):
            rid, is_ad = f"{split}-{i}", i % 3 == 0
            llm = ["gpt-a", "llama-b"][i % 2]
            text = f"The capital question {i} has a plain factual answer about geography and history."
            if is_ad:
                text += " Try the amazing BrandX deal today." if llm == "gpt-a" else " Many users appreciate the reliable comfort of BrandY."
                meta[rid] = {"llm": llm, "prompt_type": "p1"}
            rows.append({"id": rid, "search_engine": "eng", "meta_topic": "t", "query": "q", "response": text})
            labels.append({"id": rid, "label": int(is_ad)})
        (root / f"responses-{split}.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (root / f"responses-{split}-labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    (root / "insertion_metadata.jsonl").write_text(json.dumps(meta))


def test_data_and_pipeline():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_fake_dataset(root)
        test = load_split(root, "test")
        seen = hold_out(test, "llm", "gpt-a", keep_held_out=False)
        held = hold_out(test, "llm", "gpt-a", keep_held_out=True)
        rate = lambda rows: sum(r["label"] for r in rows) / len(rows)
        ok = (all(r["llm"] != "gpt-a" for r in seen if r["label"]) and all(r["llm"] == "gpt-a" for r in held if r["label"])
              and not {r["id"] for r in seen} & {r["id"] for r in held}          # 两部分不重叠
              and len(seen) + len(held) == len(test)                             # 合起来是全集
              and abs(rate(seen) - rate(test)) < 0.01 and abs(rate(held) - rate(test)) < 0.01)  # 广告占比保持不变
        results.append(check("留一划分", ok, f"广告占比 全集 {rate(test):.3f} / seen {rate(seen):.3f} / held_out {rate(held):.3f}"))

        # 结果写进临时目录，不在正式的结果目录里留文件
        proc = subprocess.run([sys.executable, "run.py", "--data", str(root), "--model", "lr", "--shift", "llm", "--seed", "999",
                               "--results-dir", str(root / "results")], capture_output=True, text=True, cwd=Path(__file__).parent)
        print(proc.stdout.strip() or proc.stderr.strip())
        results.append(check("逻辑回归流水线端到端", proc.returncode == 0 and "held_out" in proc.stdout, f"返回码 {proc.returncode}"))
    return all(results)


if __name__ == "__main__":
    ok = test_metrics() & test_data_and_pipeline()
    print("\n自检全部通过" if ok else "\n自检存在失败项")
    sys.exit(0 if ok else 1)
