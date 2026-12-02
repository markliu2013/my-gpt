r"""
阶段三 · 第二课：打开真实模型的 16 个注意力头

`attention_by_hand.py` 证明了我们理解公式。
这个文件回答另一个问题：

    训练完之后，这 4 层 × 4 头 = 16 个注意力矩阵，究竟长什么样？

做法：
    1. 加载《西游记》全本训出来的 checkpoint（03-char-gpt/checkpoints/scale/full/gpt.pt）
    2. 把一句话编码成字符 ID，跑一遍前向
    3. **在中途把每一层的注意力矩阵截下来**（不修改 model.py，只在外面复刻一次 forward）
    4. 打印统计 + ASCII 热力图

先用模型自己的 logits 校验复刻的 forward 没错，再看注意力 —— 不然图可能全是假的。

运行：
    ..\.venv\Scripts\python.exe inspect_heads.py
    ..\.venv\Scripts\python.exe inspect_heads.py --text "三藏道：“悟空，你去罢。”"
    ..\.venv\Scripts\python.exe inspect_heads.py --all-layers
"""

import argparse
import math
import os
import sys
import unicodedata

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "03-char-gpt"))

from model import GPT                      # noqa: E402
from tokenizer import CharTokenizer        # noqa: E402


DEFAULT_MODEL = os.path.join(HERE, "..", "03-char-gpt", "checkpoints", "scale", "full", "gpt.pt")
DEFAULT_TEXT = "行者道：“师父放心。”"

LEVELS = ".·:-=+*#%@"


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


# =========================================================
# 1. 复刻 forward，同时把注意力截下来
# =========================================================

@torch.no_grad()
def forward_with_attention(model: GPT, idx: torch.Tensor):
    """
    和 GPT.forward 做完全一样的事，唯一区别是每层算完注意力后
    把 [nh, T, T] 的矩阵存下来。

    为什不直接改 model.py？
        因为那是要反复用的训练代码。这里从外面复刻一遍，
        顺便验证"我们真的读懂了 forward"（下面会用 logits 对拍）。
    """
    B, T = idx.shape
    C = model.n_embd
    nh = model.n_head
    hd = C // nh

    x = model.token_embedding(idx) + model.position_embedding(torch.arange(T))
    maps = []

    for block in model.blocks:
        attn = block.attn

        xn = block.ln1(x)
        q, k, v = attn.qkv(xn).split(C, dim=2)

        q = q.view(B, T, nh, hd).transpose(1, 2)      # [B, nh, T, hd]
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(attn.mask[:, :, :T, :T] == 0, float("-inf"))
        A = F.softmax(scores, dim=-1)                 # [B, nh, T, T]
        maps.append(A[0])                             # 只取第 0 条序列

        y = A @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.proj(y)
        x = x + block.mlp(block.ln2(x))

    logits = model.lm_head(model.ln_f(x))
    return logits, maps


# =========================================================
# 2. 每个头的"性格"：四个统计量
# =========================================================

def head_stats(A: torch.Tensor):
    """
    A 是 [T, T]，A[i][j] = 第 i 个字分给第 j 个字的注意力。

    四个统计量，各自对应一种常见的行为模式：

        自身（self）     对角线平均。高 = "我只关心我自己"
        前一个（prev）   偏移 -1 的对角线。高 = "我看前一个字"（经典的 local head）
        句首（first）    第 0 列平均。高 = "我把权重丢给第一个字"（attention sink）
        熵（entropy）    −Σ a log a，除以 log T 归一化。
                        接近 1 = 平均分配；接近 0 = 只盯一个位置
    """
    T = A.size(0)

    self_att = A.diagonal().mean().item()
    prev = A.diagonal(offset=-1).mean().item() if T > 1 else 0.0
    first = A[:, 0].mean().item()

    # 熵：第 i 行能看见 i+1 个位置，就用 log(i+1) 归一化。
    # 1.0 = 完全平均，0.0 = 只盯一个位置。
    # 第 0 行只有自己，熵恒为 0，不计入平均。
    ents = []
    for i in range(1, T):
        a = A[i, : i + 1].clamp_min(1e-12)
        ents.append(float(-(a * a.log()).sum()) / math.log(i + 1))
    entropy = sum(ents) / len(ents) if ents else 0.0

    # 平均"往回看多远"：权重加权的距离
    idx = torch.arange(T, dtype=A.dtype)
    dist = (A * (idx[None, :] * -1 + idx[:, None]).clamp_min(0)).sum(-1).mean().item()

    # 有多少行，把最大权重给了同一列？
    # 有些头会长成"整段都盯住某个标记"（比如冒号），这个数字会很高。
    argmax_col = A.argmax(dim=-1)
    counts = torch.bincount(argmax_col, minlength=T)
    lock = counts.max().item() / T
    lock_col = int(counts.argmax().item())

    return {
        "self": self_att,
        "prev": prev,
        "first": first,
        "entropy": entropy,
        "dist": dist,
        "lock": lock,
        "lock_col": lock_col,
    }


def describe(s: dict) -> str:
    """把统计量翻译成一句人话。"""
    if s["lock"] >= 0.5:
        return f"锁定同一列（{s['lock']:.0%} 行）"
    if s["entropy"] < 0.25:
        return "极窄（几乎只盯一格）"

    tags = []
    if s["prev"] > 0.30:
        tags.append("看前一个字")
    if s["self"] > 0.30:
        tags.append("盯自己")
    if s["first"] > 0.35:
        tags.append("盯句首")
    if s["entropy"] > 0.92:
        tags.append("几乎平均")
    return "、".join(tags) if tags else "分散关注"


# =========================================================
# 3. 打印
# =========================================================

def _pad(s: str, w: int, align: str = "right") -> str:
    gap = " " * max(0, w - _width(s))
    return gap + s if align == "right" else s + gap


def print_table(maps, chars):
    """所有头的统计表。中文占两列，所以必须按显示宽度补空格，不能按字符数。"""
    T = len(chars)
    print()
    print(f"每行是一个头。T = {T}，平均分配时每个格子的权重 = 1/{T} = {1 / T:.3f}")
    print()

    cols = [("层", 4, "left"), ("头", 4, "left"), ("熵", 7, "right"),
            ("盯自己", 9, "right"), ("看前一字", 11, "right"),
            ("盯句首", 9, "right"), ("平均回看", 11, "right"),
            ("锁定一列", 11, "right")]
    print("".join(_pad(c, w, a) for c, w, a in cols) + "   性格")
    print("-" * 96)

    stats = []
    for li, A in enumerate(maps):
        for hi in range(A.size(0)):
            s = head_stats(A[hi])
            s.update(layer=li, head=hi)
            stats.append(s)
            row = "".join([
                _pad(f"L{li}", 4, "left"),
                _pad(f"H{hi}", 4, "left"),
                _pad(f"{s['entropy']:.3f}", 7),
                _pad(f"{s['self']:.3f}", 9),
                _pad(f"{s['prev']:.3f}", 11),
                _pad(f"{s['first']:.3f}", 9),
                _pad(f"{s['dist']:.2f}", 11),
                _pad(f"{s['lock']:.0%}", 11),
            ])
            print(row + "   " + describe(s))

    print("-" * 96)
    print("读法：熵 1.0 = 完全平均分配（等于什么都没挑）；熵 0 = 只盯一个位置。")
    print("      这批头大多在 0.8 以上 —— 1.9M 参数、2000 步的模型，注意力还很'软'。")
    print("      盯自己 / 看前一字 都 > 0.3 的头，是行为最明确的几种。")
    return stats


def print_heatmap(A, chars, title):
    """把 T×T 的注意力矩阵画成字符图。每个格子固定占 2 列。"""
    T = len(chars)
    print()
    print(title)
    print(" " * 6 + "".join(f"{j % 10} " for j in range(T)))

    for i in range(T):
        row = ""
        for j in range(T):
            if j > i:
                row += "  "       # 上三角永远是 0，留白比打点更干净
            else:
                lv = min(9, int(round(math.sqrt(max(A[i][j].item(), 0.0)) * 9)))
                row += LEVELS[lv] + " "
        print(f"{i:>2}:{chars[i]} " + row)

    print(f"  图例  {LEVELS[1]} 很小   {LEVELS[4]} 中等   {LEVELS[9]} 接近 1")


def print_top_targets(maps, chars, k=3):
    """最后一个位置（正在预测下一个字的地方）把注意力放在了谁身上。"""
    print()
    print("=" * 78)
    print(f"  最后一个字「{chars[-1]}」的注意力落在哪里（每个头取前 {k} 名）")
    print("=" * 78)
    print()
    for li, A in enumerate(maps):
        parts = []
        for hi in range(A.size(0)):
            row = A[hi][-1]
            top = torch.topk(row, k)
            parts.append(
                f"H{hi} " + " ".join(f"{chars[j]}={v:.2f}" for v, j in zip(top.values.tolist(), top.indices.tolist()))
            )
        print(f"  L{li}  " + " | ".join(parts))


def print_verdict(stats, chars):
    print()
    print("=" * 78)
    print("  这批头里，行为最极端的几个")
    print("=" * 78)

    def best(key, label, fmt="{:.3f}"):
        s = max(stats, key=lambda d: d[key])
        print(f"  {label:<12} L{s['layer']}H{s['head']}   {key} = {fmt.format(s[key])}")

    best("prev", "最像「看前一字」")
    best("self", "最像「盯自己」")
    best("first", "最像「盯句首」")
    best("dist", "回看最远", "{:.2f}")

    # 只在"挑剔的头"里找。否则 T 很小时，随便一个头也能凑出 70% 的巧合。
    picky = [d for d in stats if d["entropy"] < 0.35] or stats
    s = max(picky, key=lambda d: d["lock"])
    print(f"  {'最锁定一列':<12} L{s['layer']}H{s['head']}   "
          f"{s['lock']:.0%} 的行都指向第 {s['lock_col']} 个字符「{chars[s['lock_col']]}」"
          f"（熵 {s['entropy']:.2f}）")

    s = min(stats, key=lambda d: d["entropy"])
    print(f"  {'最挑剔':<12} L{s['layer']}H{s['head']}   entropy = {s['entropy']:.3f}")
    s = max(stats, key=lambda d: d["entropy"])
    print(f"  {'最不挑':<12} L{s['layer']}H{s['head']}   entropy = {s['entropy']:.3f}")

    # 按层看平均熵：注意力是不是越深越集中？
    by_layer = {}
    for s in stats:
        by_layer.setdefault(s["layer"], []).append(s["entropy"])
    print()
    print("  每层平均熵：" + "  ".join(
        f"L{li}={sum(v) / len(v):.3f}" for li, v in sorted(by_layer.items())
    ))


# =========================================================
# 4. 主流程
# =========================================================

def main():
    ap = argparse.ArgumentParser(description="打开真实模型的所有注意力头")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--all-layers", action="store_true", help="每个层都画热力图（默认只画第一层和最后一层）")
    ap.add_argument("--layer", type=int, default=None, help="只画某一层")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"找不到 {args.model}\n先跑 03-char-gpt/corpus_scale.py 训练出全本模型。")

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    model = GPT(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok = CharTokenizer.from_dict(ckpt["tokenizer"])
    ids, dropped = tok.encode_lenient(args.text)
    ids = ids[-model.block_size:]
    chars = [tok.itos[i] for i in ids]
    text = "".join(chars)

    T = len(ids)
    idx = torch.tensor([ids])

    print("=" * 78)
    print("  阶段三 · 第二课：真实模型的 16 个注意力头")
    print("=" * 78)
    print()
    print(f"  模型     {os.path.relpath(args.model, HERE)}")
    print(f"  结构     {model.n_layer} 层 × {model.n_head} 头，每头 {model.n_embd // model.n_head} 维")
    print(f"  训练     {ckpt.get('step')} 步，val loss {ckpt.get('val_loss'):.4f}")
    print(f"  句子     {text}    （T = {T} 个字符）")
    if dropped:
        print(f"  注意     有 {len(dropped)} 个字符不在词表里，已丢弃：{''.join(dropped)}")

    logits, maps = forward_with_attention(model, idx)

    # ---- 先证明复刻的 forward 是对的 ----
    with torch.no_grad():
        ref, _ = model(idx)
    diff = (ref - logits).abs().max().item()
    print(f"  自检     复刻 forward 与模型原始 logits 的最大误差 = {diff:.2e} "
          f"{'✓' if diff < 1e-4 else '✗ 复刻错了，下面的图不可信'}")

    stats = print_table(maps, chars)

    # ---- 热力图 ----
    if args.layer is not None:
        layers = [args.layer]
    elif args.all_layers:
        layers = list(range(len(maps)))
    else:
        layers = sorted({0, len(maps) - 1})

    for li in layers:
        A = maps[li]
        for hi in range(A.size(0)):
            s = head_stats(A[hi])
            print_heatmap(
                A[hi], chars,
                f"L{li}H{hi}   熵={s['entropy']:.2f}  看前一字={s['prev']:.2f}  "
                f"盯自己={s['self']:.2f}  盯句首={s['first']:.2f}   [{describe(s)}]"
            )

    if len(layers) < len(maps):
        print()
        print(f"  （只画了第 {layers[0]} 层和第 {layers[-1]} 层；"
              f"看全部 16 张加 --all-layers，看单层用 --layer 2）")

    print_top_targets(maps, chars)
    print_verdict(stats, chars)

    print()
    print("=" * 78)
    print("  怎么读这些图")
    print("=" * 78)
    print("""
  1. 上三角永远是空白 —— 那是因果掩码，不是模型没学会。
  2. 第 0 行永远只有一个格子，权重必然是 1.00 —— 它只能看见自己。
  3. 一行里最亮的那个格子，就是这个位置"从谁那里取信息"。
  4. 同一个字在不同层里的行为可以完全不同：
     浅层多半在整理相邻字符（看前一字、盯自己），
     深层才开始出现"盯句首""跨很远"这类更抽象的模式。
  5. 熵高的头不是"坏了"。多头本来就需要分工：
     有的头很挑剔（低熵），有的头提供一个"平均背景"（高熵），
     最后 W_O 把所有头的结果混在一起用。""")

    print()
    print("下一步：`python attention_by_hand.py --help` 回看公式，")
    print("或者把 --text 换成你想看的句子，验证某个头是不是真的只在做一件事。")


if __name__ == "__main__":
    main()
