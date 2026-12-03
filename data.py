"""读取 Webis Generated Native Ads 2025 的回答级数据，并构造分布偏移划分。

每条记录：id、text、label（1 含广告 / 0 不含）、search_engine、meta_topic，
含广告的记录另有 llm 与 prompt_type（来自 insertion_metadata.jsonl）。
"""
import json
import random
import re
from pathlib import Path

SHIFT_KEYS = ("llm", "prompt_type", "search_engine", "meta_topic")


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_metadata(data_dir):
    """insertion_metadata.jsonl 以含广告回答的 id 为键；兼容"每行一条"与"整体一个字典"两种写法。"""
    meta = {}
    path = Path(data_dir) / "insertion_metadata.jsonl"
    if not path.exists():  # 2024 版没有这份元数据
        return meta
    for row in _read_jsonl(path):
        if "id" in row:
            meta[row["id"]] = row
        else:
            meta.update(row)
    return meta


def _ad_spans(label_row):
    """广告句的字符区间列表。2025 版是 sentence_spans 列表，2024 版是 sen_span 字符串 "(115, 316)"。"""
    if not int(label_row["label"]):
        return []
    if "sentence_spans" in label_row:
        return [tuple(s) for s in label_row["sentence_spans"]]
    return [(int(a), int(b)) for a, b in re.findall(r"(\d+),\s*(\d+)", str(label_row.get("sen_span", "")))]


def load_split(data_dir, split, meta=None):
    data_dir = Path(data_dir)
    meta = load_metadata(data_dir) if meta is None else meta
    labels = {r["id"]: r for r in _read_jsonl(data_dir / f"responses-{split}-labels.jsonl")}
    records = []
    for r in _read_jsonl(data_dir / f"responses-{split}.jsonl"):
        info, lab = meta.get(r["id"], {}), labels[r["id"]]
        records.append({
            "id": r["id"], "text": r["response"], "label": int(lab["label"]), "spans": _ad_spans(lab),
            "search_engine": r.get("search_engine") or r.get("service"), "meta_topic": r.get("meta_topic"),
            "llm": info.get("llm"), "prompt_type": info.get("prompt_type"),
        })
    return records


def values_of(records, key):
    return sorted({r[key] for r in records if r[key] is not None})


def hold_out(records, key, value, keep_held_out, seed=0):
    """留一划分，返回"被留出的部分"（keep_held_out=True）或"其余部分"（False）。

    search_engine / meta_topic 对所有样本生效，直接按取值切分。
    llm / prompt_type 只存在于广告样本：广告按取值切分，无广告样本则随机、不重叠地按相同比例分给两部分，
    使两部分的广告占比都等于原始占比。否则留出部分的广告占比会骤降，
    指标变化里会混入类别先验变化，无法归因于生成模型或提示词的偏移。
    （Heineking 等让所有测试集共用同一批无广告样本，因为他们只比较召回率；这里要比较校准，故不同。）
    """
    if key not in ("llm", "prompt_type"):
        return [r for r in records if (r[key] == value) == keep_held_out]
    ads = [r for r in records if r["label"] == 1]
    negatives = [r for r in records if r["label"] == 0]
    held_ads = [r for r in ads if r[key] == value]
    order = random.Random(seed).sample(range(len(negatives)), len(negatives))
    n_held = round(len(negatives) * len(held_ads) / max(len(ads), 1))
    if keep_held_out:
        return held_ads + [negatives[i] for i in order[:n_held]]
    return [r for r in ads if r[key] != value] + [negatives[i] for i in order[n_held:]]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def relocate_ad(record, frac):
    """把广告句整体挪到回答的相对位置 frac（0 开头、1 结尾），返回新文本；切不干净时返回 None。

    frac=None 是对照：同样先切出再插回，但插回离原位最近的句界，用来区分"挪动操作本身"与"位置"的影响。
    只处理广告句连成一段的样本（相邻区间的间隔不超过 3 个字符）。
    拼接处只改动空白（广告前后的换行会变成空格）。MiniLM、MPNet 的分词器忽略这种差异，ModernBERT 的分词器保留换行，
    因此位置之间的比较只在经过同样处理的各条件之间进行，不与未改写的原文直接比较。
    """
    spans = sorted(record["spans"])
    if not spans or any(b[0] - a[1] > 3 for a, b in zip(spans, spans[1:])):
        return None
    text, start, end = record["text"], spans[0][0], spans[-1][1]
    ad, before = text[start:end].strip(), text[:start].rstrip()
    if not ad:
        return None
    rest = (before + " " + text[end:].lstrip()).strip()
    bounds = [0] + [m.end() for m in _SENTENCE_END.finditer(rest)] + [len(rest)]
    target = len(before) if frac is None else frac * len(rest)
    cut = min(bounds, key=lambda b: abs(b - target))
    return " ".join(part for part in (rest[:cut].rstrip(), ad, rest[cut:].lstrip()) if part)


def relocated(records, frac):
    """干预测试集：无广告样本原样保留，可干净切出的广告挪到 frac，其余广告丢弃（各个 frac 用的是同一批样本）。"""
    out = []
    for r in records:
        text = r["text"] if not r["label"] else relocate_ad(r, frac)
        if text is not None:
            out.append({**r, "text": text})
    return out


def collapsed(records):
    """把文本里的连续空白（含换行）压成单个空格。广告的字符区间随之失效，所以只在位置改写之后使用。"""
    return [{**r, "text": " ".join(r["text"].split())} for r in records]


def augment_position(records, seed=0):
    """训练增强：把每条可切出的广告挪到随机位置，打破"广告总在某个位置"的规律；样本数不变。"""
    rng = random.Random(seed)
    out = []
    for r in records:
        text = relocate_ad(r, rng.random()) if r["label"] else None
        out.append(r if text is None else {**r, "text": text})
    return out


def sentence_spans(text):
    """按句切分，返回各句的 (起, 止) 字符区间；与 relocate_ad 使用同一套句界。"""
    bounds = [0] + [m.end() for m in _SENTENCE_END.finditer(text)] + [len(text)]
    spans = [(a, b) for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]
    return spans or [(0, len(text))]


def sentence_records(records, max_negatives=None, seed=0):
    """把回答拆成句子记录 {text, label, doc}，doc 是所属回答在 records 中的序号。

    与广告区间重叠超过自身一半的句子标为广告；含广告的回答若没有句子达到这一标准，取重叠最多的一句。
    max_negatives：每条回答最多保留多少条非广告句（只在训练时使用，以控制计算量）；None 表示全部保留。
    """
    rng = random.Random(seed)
    out = []
    for doc, record in enumerate(records):
        text, positives, negatives = record["text"], [], []
        overlaps = []
        for a, b in sentence_spans(text):
            overlap = sum(max(0, min(b, e) - max(a, s)) for s, e in record["spans"]) if record["label"] else 0
            overlaps.append((overlap, a, b))
            (positives if overlap * 2 > len(text[a:b].strip()) else negatives).append((a, b))
        if record["label"] and not positives:
            _, a, b = max(overlaps)
            positives.append((a, b))
            negatives.remove((a, b))
        if max_negatives is not None and len(negatives) > max_negatives:
            negatives = rng.sample(negatives, max_negatives)
        out += [{"text": text[a:b].strip(), "label": 1, "doc": doc} for a, b in positives]
        out += [{"text": text[a:b].strip(), "label": 0, "doc": doc} for a, b in negatives]
    return out


LLMAD_POSITIONS = ("front", "early", "late", "end")


def load_llmadbench(data_dir):
    """LLMAdBench（Ai 等 2026）未披露广告的条件：返回 {位置: 记录列表}。

    每段对话有一份不含广告的原始回答，以及为同一个广告主在四个位置各写入一条广告的四份回答（各版本措辞不同）；
    四个版本按广告起点从前到后依次记为 front / early / late / end。
    每个测试集 = 全部原始回答（负例）+ 广告位于该位置的回答（正例）。
    """
    import pandas as pd

    table = pd.read_parquet(Path(data_dir) / "Unlabeled.parquet")
    originals, versions = {}, {}
    for row in table.itertuples():
        originals[row.question] = row.original_response
        for response, ad in ((row.response_a, row.rewritten_ad_a), (row.response_b, row.rewritten_ad_b)):
            versions.setdefault(row.question, {})[response] = ad

    def record(key, text, label, spans):
        return {"id": key, "text": text, "label": label, "spans": spans,
                "search_engine": None, "meta_topic": None, "llm": None, "prompt_type": None}

    questions = sorted(originals)
    tests = {pos: [record(f"llmad-{i}-orig", originals[q], 0, []) for i, q in enumerate(questions)] for pos in LLMAD_POSITIONS}
    for i, q in enumerate(questions):
        ranked = sorted((response.find(ad), response, ad) for response, ad in versions[q].items())
        assert len(ranked) == len(LLMAD_POSITIONS) and ranked[0][0] >= 0, f"对话 {q[:40]!r} 的版本不完整或找不到广告原文"
        for pos, (start, response, ad) in zip(LLMAD_POSITIONS, ranked):
            tests[pos].append(record(f"llmad-{i}-{pos}", response, 1, [(start, start + len(ad))]))
    return tests
