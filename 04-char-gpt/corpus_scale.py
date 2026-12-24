"""
MyGPT-002 补充实验：语料规模 -> 记忆程度

要回答的问题
    前面用 1 KB 语料训练，模型生成的文字和原文一字不差。
    那到底要多少字，它才会从"背书"变成"造句"？

控制变量
    模型 4 层 128 维（约 84 万参数）、训练 2000 步、batch 24、block 64、同一个 seed。
    唯一变化的是语料长度：1 KB / 10 KB / 100 KB / 72 万（全文）。

三个指标
    1. Train / Val Loss   最常规的损失
    2. 逐字复述长度        给模型 32 个字，让它贪婪地往下写 48 个，
                          统计"和原文连续对得上"多少个字（48 = 完全背下来）
    3. 最长原样片段        给一个语料里没有的开头，采样 80 字，
                          看其中最长的一段能在训练语料里原样找到多少字
                          （80 = 整段是原文，个位数 = 真在造新句子）

运行：
    python corpus_scale.py                      # 四档全跑，约 10 分钟
    python corpus_scale.py --steps 1000         # 快一点
    python corpus_scale.py --tiers 100k,full    # 只跑指定档
    python corpus_scale.py --skip-train         # 复用已有 checkpoint，只重算指标
"""

import argparse
import json
import os
import time

import torch

from data import build_dataset
from model import GPT
from probe import load as load_model
from train import train

# =========================
# 1. 实验配置
# =========================

TIERS = [
    {"tag": "1k", "label": "1 KB", "path": "data/xiyouji_1k.txt"},
    {"tag": "10k", "label": "10 KB", "path": "data/xiyouji_10k.txt"},
    {"tag": "100k", "label": "100 KB", "path": "data/xiyouji_100k.txt"},
    {"tag": "full", "label": "72 万（全文）", "path": "data/xiyouji_full.txt"},
]

# 控制组：同样的 100 KB 语料，训练步数 ×3。
# 用来区分"数据太多记不住"和"只是没训够"——这两件事结论完全不同。
EXTRA_TIERS = [
    {"tag": "100k_6k", "label": "100 KB · 6000 步", "path": "data/xiyouji_100k.txt",
     "steps": 6000},
]

BASE_CFG = {
    "batch_size": 24,
    "block_size": 64,
    "max_iters": 2000,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "dropout": 0.1,
    "seed": 42,
    "device": "cpu",          # 四档都在同一颗 CPU 上跑，耗时可比
    "eval_interval": 500,
}

OUT_ROOT = "checkpoints/scale"


# =========================
# 2. 记忆 / 造句 指标
# =========================

@torch.no_grad()
def greedy_continue(model: GPT, idx: torch.Tensor, n: int) -> torch.Tensor:
    """贪婪解码：每一步都取概率最高的那个字符。"""
    model.eval()
    cur = idx
    for _ in range(n):
        logits, _ = model(cur[:, -model.block_size:])
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur = torch.cat([cur, nxt], dim=1)
    return cur


@torch.no_grad()
def recall_length(model, data, device, ctx: int = 32, new: int = 48,
                  samples: int = 20, seed: int = 0) -> float:
    """
    逐字复述长度。

    从训练文本里随机取 20 个位置，喂给它 32 个已知字符，
    让它贪婪地往下写 48 个，数一数连续写对多少个。

    48 = 完全背下来了（它就是在复读原文）
     3 = 只记住了"逗号后面大概接什么"这种局部统计
    """
    g = torch.Generator().manual_seed(seed)
    hi = len(data) - ctx - new - 1
    if hi <= ctx:
        return 0.0

    starts = torch.randint(ctx, hi, (samples,), generator=g)
    total = 0

    for s in starts.tolist():
        prefix = data[s:s + ctx]
        truth = data[s + ctx:s + ctx + new].tolist()
        out = greedy_continue(model, prefix.view(1, -1).to(device), new)[0, ctx:].tolist()

        matched = 0
        for got, want in zip(out, truth):
            if got != want:
                break
            matched += 1
        total += matched

    return total / samples


def longest_verbatim_span(text: str, corpus: str) -> int:
    """
    找出 text 里最长的一段，能在 corpus 中原样找到，返回它的长度。

    用二分搜索长度 + 逐位置检查，80 字的文本 × 72 万字语料也很快。
    """
    n = len(text)
    best = 0

    for i in range(n):
        lo, hi = best + 1, n - i          # 至少要比当前最好成绩长才有意义
        while lo <= hi:
            mid = (lo + hi) // 2
            if text[i:i + mid] in corpus:
                best = max(best, mid)
                lo = mid + 1
            else:
                hi = mid - 1
    return best


@torch.no_grad()
def novelty_stats(model, tokenizer, prompt: str, train_text: str,
                  device, length: int = 80, seed: int = 0) -> dict:
    """
    给一个"训练时没见过"的开头，让它自由写 80 个字，看有多少是新的。
    """
    ids, skipped = tokenizer.encode_lenient(prompt)
    if skipped or not ids:
        return {"prompt": prompt, "text": "", "span": 0, "hit8": 0.0, "note": "提示词含词表外字符"}

    torch.manual_seed(seed)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=length, temperature=0.9, top_k=40)
    full = tokenizer.decode(out[0].tolist())
    cont = full[len(prompt):]

    grams = [cont[i:i + 8] for i in range(max(0, len(cont) - 7))]
    hit = sum(1 for g in grams if g in train_text)

    return {
        "prompt": prompt,
        "text": cont,
        "span": longest_verbatim_span(cont, train_text),
        "hit8": hit / max(1, len(grams)),
        "prompt_seen": prompt in train_text,
    }


# =========================
# 3. 单档实验
# =========================

def run_one(tier: dict, args) -> dict:
    tag = tier["tag"]
    out_dir = os.path.join(OUT_ROOT, tag)
    ckpt_path = os.path.join(out_dir, "gpt.pt")

    cfg = {**BASE_CFG, "data_path": tier["path"], "out_dir": out_dir,
           "max_iters": tier.get("steps", args.steps)}

    print("=" * 68)
    print(f"[{tag}] 语料 {tier['path']}")
    print("=" * 68)

    res = None
    if args.skip_train and os.path.exists(ckpt_path):
        print("复用已有 checkpoint，跳过训练")
    else:
        res = train(cfg, verbose=False, sample_prompt="")

    model, tokenizer, ckpt = load_model(ckpt_path, torch.device("cpu"))

    if res is None:
        # 复用 checkpoint 时，loss 从 checkpoint 里读，保证和当初训练的一致
        hist = ckpt.get("history") or []
        info = {
            "train": hist[-1]["train"] if hist else None,
            "val": ckpt.get("val_loss"),
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": 0.0,
            "vocab_size": tokenizer.vocab_size,
        }
    else:
        info = res

    text, _, train_data, val_data = build_dataset(tier["path"])
    train_text = tokenizer.decode(train_data.tolist())
    val_text = tokenizer.decode(val_data.tolist())

    # 指标 1：逐字复述
    recall = recall_length(model, train_data, torch.device("cpu"))

    # 指标 2：造句能力。提示词从验证集里取 —— 这一段训练时没见过
    # 起点跳过标点和换行，免得提示词是「。正是百川会」这种怪开头
    start = 0
    while start < len(val_text) - 6 and val_text[start] in "。，、：；！？”\n ":
        start += 1
    prompt = val_text[start:start + 6].replace("\n", "")
    nov = novelty_stats(model, tokenizer, prompt, train_text, torch.device("cpu"))

    # 参数量 / 字符数：判断"记不住"的关键比值
    n_char = len(text)
    ratio = info["params"] / n_char if info["params"] else 0

    row = {
        "tag": tag,
        "label": tier["label"],
        "chars": n_char,
        "vocab": tokenizer.vocab_size,
        "params": info["params"],
        "ratio": ratio,
        "train_loss": info["train"],
        "val_loss": info["val"],
        "recall": recall,
        "span": nov["span"],
        "hit8": nov["hit8"],
        "prompt": prompt,
        "sample": nov["text"],
        "seconds": info["seconds"],
    }

    print(f"  语料 {n_char:>8,} 字符 | 词表 {tokenizer.vocab_size} | 参数量 {info['params']:,}")
    print(f"  参数/字符 = {ratio:.2f} : 1")
    if info["train"] is not None:
        print(f"  Train {info['train']:.4f} | Val {info['val']:.4f} | 耗时 {info['seconds']:.0f}s")
    print(f"  逐字复述长度 {recall:.1f} / 48")
    print(f"  最长原样片段 {nov['span']} / {len(nov['text'])} 字 | 8 字命中 {nov['hit8']:.0%}")
    print(f"  提示词「{prompt}」在训练语料中：{'有' if nov.get('prompt_seen') else '没有'}")
    print("  生成：" + nov["text"].replace("\n", " ⏎ ")[:160])
    print()

    return row


# =========================
# 4. 汇总报告
# =========================

def write_report(rows: list, steps: int, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    lines = [
        "# 语料规模 -> 记忆程度（《西游记》对照实验）",
        "",
        f"统一条件：4 层 128 维、{steps} 步、batch 24、block 64、seed 42、纯 CPU。",
        "语料都是同一本书的前缀，1 KB ⊂ 10 KB ⊂ 100 KB ⊂ 全文，只改长度。",
        "「100 KB · 6000 步」是控制组：同样的语料，训练步数 ×3，用来区分\"记不住\"和\"没训够\"。",
        "",
        "| 语料 | 字符数 | 词表 | 参数量 | 参数/字符 | Train Loss | Val Loss | 逐字复述 | 最长原样片段 | 8 字命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f"| {r['label']} | {r['chars']:,} | {r['vocab']} | {r['params']:,} | "
            f"{r['ratio']:.2f} : 1 | {r['train_loss']:.4f} | {r['val_loss']:.4f} | "
            f"{r['recall']:.1f}/48 | {r['span']} 字 | {r['hit8']:.0%} |"
        )

    lines += ["", "## 生成样例", ""]
    for r in rows:
        lines += [
            f"**{r['label']}** · 提示词「{r['prompt']}」（训练集里没有）",
            "",
            "```",
            r["sample"].strip().replace("\n", "\n"),
            "```",
            "",
        ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=BASE_CFG["max_iters"])
    p.add_argument("--tiers", default="", help="逗号分隔，如 1k,100k；默认全跑")
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args()

    all_tiers = TIERS + EXTRA_TIERS
    tiers = TIERS
    if args.tiers:
        want = {t.strip() for t in args.tiers.split(",")}
        tiers = [t for t in all_tiers if t["tag"] in want]
        missing = want - {t["tag"] for t in tiers}
        if missing:
            raise SystemExit(f"未知的档位: {missing}，可选 {[t['tag'] for t in all_tiers]}")

    t0 = time.time()
    new_rows = [run_one(t, args) for t in tiers]

    # 和已有结果合并：允许分批跑（先跑 4 档，再单独补控制组）
    os.makedirs(OUT_ROOT, exist_ok=True)
    res_path = os.path.join(OUT_ROOT, "results.json")
    rows = []
    if os.path.exists(res_path):
        rows = json.load(open(res_path, encoding="utf-8"))
    rows = [r for r in rows if r["tag"] not in {n["tag"] for n in new_rows}] + new_rows
    rows.sort(key=lambda r: (r["chars"], r["tag"]))

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    write_report(rows, args.steps, os.path.join(OUT_ROOT, "report.md"))

    print("=" * 68)
    print(f"{'语料':<8}{'参数量':>10}{'参/字':>10}{'Train':>9}{'Val':>9}{'复述':>8}{'片段':>8}")
    for r in rows:
        print(f"{r['label']:<8}{r['params']:>10,}{r['ratio']:>10.2f}"
              f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}"
              f"{r['recall']:>7.1f}{r['span']:>7}")
    print("=" * 68)
    print(f"总耗时 {time.time() - t0:.0f} 秒 → {OUT_ROOT}/report.md")


if __name__ == "__main__":
    main()
