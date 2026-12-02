r"""
阶段三 · 第三课：删掉一个头，看它到底有多重要

看懂热力图之后，最容易犯的一个错是：

    "这个头权重这么集中，它一定很重要。"

不一定。注意力权重说的是"取了多少信息"，不是"这些信息对预测有多大影响"。
验证方法很直接：把一个头的注意力换成**平均分配**（等于"它什么都没挑"），
看 loss 涨多少。

    Δloss ≈ 0     这个头在摸鱼（或者它的信息别处也有）
    Δloss 很大    这个头真的在干活

运行：
    ..\.venv\Scripts\python.exe head_ablation.py
    ..\.venv\Scripts\python.exe head_ablation.py --n-batches 16
"""

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "03-char-gpt")
sys.path.insert(0, ROOT)

from model import GPT                  # noqa: E402
from tokenizer import CharTokenizer    # noqa: E402


DEFAULT_MODEL = os.path.join(ROOT, "checkpoints", "scale", "full", "gpt.pt")
DEFAULT_DATA = os.path.join(ROOT, "data", "xiyouji_full.txt")


@torch.no_grad()
def batch_loss(model: GPT, idx, targets, drop=None):
    """
    跑一遍前向并算 loss。

    drop(li, hi) -> bool：返回 True 表示"这一层的这个头被换成平均分配"。
    drop = None 表示原样跑。
    """
    B, T = idx.shape
    C, nh = model.n_embd, model.n_head
    hd = C // nh

    x = model.token_embedding(idx) + model.position_embedding(torch.arange(T))
    uniform = None

    for li, block in enumerate(model.blocks):
        attn = block.attn
        q, k, v = attn.qkv(block.ln1(x)).split(C, dim=2)
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(attn.mask[:, :, :T, :T] == 0, float("-inf"))
        A = F.softmax(scores, dim=-1)

        if drop is not None and any(drop(li, hi) for hi in range(nh)):
            if uniform is None:
                # 可见位置均分：第 i 行把 1/(i+1) 分给前 i+1 个位置
                m = attn.mask[:, :, :T, :T]
                uniform = m.expand(B, nh, T, T) / m.sum(-1, keepdim=True)
            A = A.clone()
            for hi in range(nh):
                if drop(li, hi):
                    A[:, hi] = uniform[:, hi]

        y = (A @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.proj(y)
        x = x + block.mlp(block.ln2(x))

    logits = model.lm_head(model.ln_f(x))
    return F.cross_entropy(logits.reshape(-1, model.vocab_size), targets.reshape(-1)).item()


@torch.no_grad()
def head_entropy(model: GPT, idx):
    """顺便把每个头的熵也算出来，放在同一张表里对比。"""
    B, T = idx.shape
    C, nh = model.n_embd, model.n_head
    hd = C // nh

    x = model.token_embedding(idx) + model.position_embedding(torch.arange(T))
    ents = {}

    for li, block in enumerate(model.blocks):
        attn = block.attn
        q, k, v = attn.qkv(block.ln1(x)).split(C, dim=2)
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(attn.mask[:, :, :T, :T] == 0, float("-inf"))
        A = F.softmax(scores, dim=-1)

        for hi in range(nh):
            # 第 i 行能看见 i+1 个位置，就用 log(i+1) 当分母归一化。
            # 第 0 行只有自己，熵恒为 0，跳过，否则会把平均值拉低。
            row_ent = []
            for i in range(1, T):
                a = A[0, hi, i, : i + 1]
                row_ent.append(float(-(a * a.clamp_min(1e-12).log()).sum()) / math.log(i + 1))
            ents[(li, hi)] = sum(row_ent) / len(row_ent) if row_ent else 0.0

        y = (A @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.proj(y)
        x = x + block.mlp(block.ln2(x))

    return ents


def main():
    ap = argparse.ArgumentParser(description="逐个删掉注意力头，看 loss 的变化")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    model = GPT(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok = CharTokenizer.from_dict(ckpt["tokenizer"])
    text = open(args.data, encoding="utf-8").read()
    data = torch.tensor(tok.encode_lenient(text)[0], dtype=torch.long)

    # 用最后 10% 做评测：训练时没见过，能反映"泛化时依赖哪个头"
    eval_data = data[int(len(data) * 0.9):]
    T = args.block_size
    if len(eval_data) <= T + 1:
        raise SystemExit("评测数据太短")

    g = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(0, len(eval_data) - T - 1, (args.n_batches,), generator=g)
    batches = [(eval_data[s:s + T].unsqueeze(0), eval_data[s + 1:s + T + 1].unsqueeze(0))
               for s in starts.tolist()]
    batches = [(x.repeat(args.batch_size, 1), y.repeat(args.batch_size, 1)) for x, y in batches]

    print("=" * 84)
    print("  阶段三 · 第三课：删掉一个头，看它到底有多重要")
    print("=" * 84)
    print()
    print(f"  模型     {os.path.relpath(args.model, HERE)}  "
          f"（{model.n_layer} 层 × {model.n_head} 头）")
    print(f"  评测     {args.data.split(os.sep)[-1]} 最后 10%，"
          f"{args.n_batches} 批 × batch {args.batch_size} × {T} 字")

    base = sum(batch_loss(model, x, y) for x, y in batches) / len(batches)
    print(f"  基线     loss = {base:.4f}")
    print()

    ents = head_entropy(model, batches[0][0][:1])
    rows = []
    for li in range(model.n_layer):
        for hi in range(model.n_head):
            drop = (lambda a, b: a == li and b == hi)
            loss = sum(batch_loss(model, x, y, drop) for x, y in batches) / len(batches)
            rows.append({"layer": li, "head": hi, "loss": loss, "delta": loss - base,
                         "entropy": ents[(li, hi)]})

    rows.sort(key=lambda r: -r["delta"])

    print(f"{'排名':<5}{'头':<8}{'删掉后 loss':>13}{'Δloss':>10}{'熵':>8}   读法")
    print("-" * 84)
    for k, r in enumerate(rows, 1):
        tag = "这个头在干活" if r["delta"] > 0.02 else ("基本没影响" if r["delta"] < 0.005 else "有一点影响")
        print(f"{k:<5}L{r['layer']}H{r['head']:<6}{r['loss']:>13.4f}{r['delta']:>+10.4f}"
              f"{r['entropy']:>8.3f}   {tag}")

    # 整层删掉
    print()
    print("整层一起删（4 个头的注意力全部换成平均分配）：")
    layer_rows = []
    for li in range(model.n_layer):
        drop = (lambda a, b, L=li: a == L)
        loss = sum(batch_loss(model, x, y, drop) for x, y in batches) / len(batches)
        layer_rows.append((li, loss - base))
        print(f"  L{li}    Δloss = {loss - base:+.4f}")

    # 熵和重要性的关系
    lo = [r for r in rows if r["entropy"] < 0.5]
    hi = [r for r in rows if r["entropy"] >= 0.5]
    print()
    print("=" * 84)
    print("  结论")
    print("=" * 84)
    if lo and hi:
        top = rows[0]
        bottom = rows[-1]
        picky = min(rows, key=lambda r: r["entropy"])
        single = sum(r["delta"] for r in rows if r["layer"] == 0)
        print(f"""
  最重要的头   L{top['layer']}H{top['head']}  删掉后 loss {top['delta']:+.4f}
  最不重要     L{bottom['layer']}H{bottom['head']}  删掉后 loss {bottom['delta']:+.4f}
              （负数说明删掉反而略好，在噪声范围内，等于"这个头可有可无"）

  熵 < 0.5 的头（看着最"专注"）：平均 Δloss = {sum(r['delta'] for r in lo) / len(lo):+.4f}，共 {len(lo)} 个
  熵 ≥ 0.5 的头（看着最"随便"）：平均 Δloss = {sum(r['delta'] for r in hi) / len(hi):+.4f}，共 {len(hi)} 个

  最"专注"的头 L{picky['layer']}H{picky['head']}（熵 {picky['entropy']:.3f}，就是那个盯住冒号的头），
  删掉它 loss 只变化 {picky['delta']:+.4f} —— 排在第 {rows.index(picky) + 1} / {len(rows)} 位。

  所以：**注意力集中 ≠ 这个头重要。**
  一个头可以把权重死死压在某一个字上，但那个字的信息可能本来就已经通过
  别的位置、别的头传过来了 —— 删掉它，模型照样能预测。
  反过来，一个看起来"到处都看一点"的头，可能承载着无法替代的汇总信息。

  再看整层删除：L0 的 4 个头单独删，涨幅加起来是 {single:+.4f}，
  但整层一起删是 {dict(layer_rows)[0]:+.4f}（见上面那张表）。
  单个头删掉时，同层其他头能把它漏掉的信息补上；整层删掉就没人补了。
  这叫**冗余**，也是多头结构"不容易坏"的原因。

  一句话：读注意力图只能看出"它在看什么"，看不出"它有多重要"。
  想知道重要性，唯一的办法是删掉它、看 loss —— 就是这个脚本做的事。""")

    print()
    print("  注意 1：熵会随序列长度变化。inspect_heads.py 用 11 个字的句子，")
    print("          这里用 64 个字的窗口，所以同一个头的熵数值不同（排序关系一致）。")
    print("  注意 2：单 seed、2000 步的模型，Δloss 量级只有 1e-2，")
    print("          排名别看太细，看数量级和'有没有超过 0.02'这条线。")


if __name__ == "__main__":
    main()
