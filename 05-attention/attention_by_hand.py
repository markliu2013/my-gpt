r"""
阶段三 · 第一课：把 Self-Attention 的每个数字手算一遍

这个文件不训练、不优化，只做一件事：

    用 4 个字符、4 维向量、1 个注意力头，
    把 Q、K、V、QKᵀ、缩放、掩码、softmax、加权求和
    逐步算出来，打印成矩阵。

最后一步会把它和 `04-char-gpt/model.py` 里的 CausalSelfAttention 对拍：
如果手算结果和模型跑出来的输出一致（误差 < 1e-9），说明我们真的把它拆开了。

运行：
    ..\.venv\Scripts\python.exe attention_by_hand.py
"""

import math
import unicodedata

import torch

# 把 04-char-gpt 里的真实模块借过来做对拍。
# 这一步很重要：不是"我另写一个 attention 演一遍"，
# 而是"我手算的结果，喂给真正的模型代码，输出一模一样"。
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04-char-gpt"))
from model import CausalSelfAttention  # noqa: E402


# =========================================================
# 0. 打印工具：把矩阵排整齐
# =========================================================

RESET = "\033[0m"


def _width(s: str) -> int:
    """估算字符串在终端里占几列：中文算 2 列，英文算 1 列。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, w: int, right: bool = False) -> str:
    gap = " " * max(0, w - _width(s))
    return gap + s if right else s + gap


def show(name: str, m: torch.Tensor, row_labels=None, col_labels=None,
         cell: int = 8, note: str = ""):
    """
    打印一个二维矩阵。

    row_labels / col_labels 给的是每个位置对应的字符，
    这样你能看到"这一行是哪个字在看哪个字"，而不是一堆下标。
    """
    m = m.tolist()
    rows, cols = len(m), len(m[0])

    print(f"\n{name}")
    if note:
        print(f"  {note}")

    head = " " * (cell + 1)
    if col_labels:
        head += "".join(_pad(str(c), cell, right=True) for c in col_labels)
        print(head)

    for i in range(rows):
        line = ""
        if row_labels:
            line += _pad(f"{i}:{row_labels[i]}", cell, right=True) + " "
        else:
            line += _pad(str(i), cell, right=True) + " "
        for j in range(cols):
            v = m[i][j]
            txt = "  -inf" if v == float("-inf") else f"{v:6.3f}"
            line += _pad(txt, cell, right=True)
        print(line)


def section(n: str, title: str):
    print()
    print("=" * 78)
    print(f"  {n}  {title}")
    print("=" * 78)


# =========================================================
# 1. 准备一组"看得懂"的输入
# =========================================================
#
# 真实模型里 d_model = 128、4 个头，数字太多看不清。
# 这里缩到 4 个字符、4 维向量，每一行就是一个字的向量表示。
#
#     X 的形状 [T=4, C=4]
#
# 注意：这些数字是我随手选的（真实模型里是学出来的），
# 目的只有一个 —— 让每一步的算术都能在纸上核对。

CHARS = ["我", "爱", "学", "习"]
T, C = len(CHARS), 4

X = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],   # 我
    [0.0, 1.0, 1.0, 1.0],   # 爱
    [1.0, 2.0, 0.0, 1.0],   # 学
    [1.0, 1.0, 0.0, 0.0],   # 习
], dtype=torch.double)

# 三个投影矩阵。每个矩阵把 4 维输入变成 4 维输出，
# 但"问的问题"不同：W_Q 问"我想要什么"，W_K 答"我有什么"，W_V 给"要就拿走"。
W_Q = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, -1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, 1.0],
], dtype=torch.double)

W_K = torch.tensor([
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
], dtype=torch.double)

W_V = torch.tensor([
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=torch.double)


def part_a_single_head():
    section("A", "一个头，从头算到尾")

    print("""
输入是 4 个字符，每个字符 4 维：
    我 = [1, 0, 1, 0]
    爱 = [0, 1, 1, 1]
    学 = [1, 2, 0, 1]
    习 = [1, 1, 0, 0]

接下来每一步都只做四则运算：乘、加、除、取指数。""")

    show("① 输入 X", X, row_labels=CHARS,
         note="[T=4, C=4]  每一行是一个字符的向量")

    show("② W_Q（Query，我想找什么）", W_Q,
         note="[C=4, C=4]  可学习参数，实际是学出来的")
    show("③ W_K（Key，我有什么）", W_K)
    show("④ W_V（Value，关注我能拿到什么）", W_V)

    # ---- Q / K / V ----
    # nn.Linear 算的是 x · Wᵀ：输出第 i 维 = 输入向量与 W 第 i 行的点积。
    # 所以注意力里普遍写成 W 是"检测器"：W_Q 的每一行在检测输入里的某种模式。
    Q = X @ W_Q.T
    K = X @ W_K.T
    V = X @ W_V.T

    section("A-1", "第一步：Q = X · W_Qᵀ（矩阵乘法 = 批量点积）")

    ei, ej = T - 1, 0
    expr = " + ".join(
        f"{X[ei][d].item():.0f}×{W_Q[ej][d].item():.0f}" for d in range(C)
    )
    print(f"""
"矩阵乘法"这四个字常让人发慌，其实它就是逐行逐列算点积：

    Q[{ei}][{ej}] = X 第 {ei} 行 · W_Q 第 {ej} 行
            = {expr}
            = {Q[ei][ej].item():.0f}

X 是 [4,4]，W_Qᵀ 是 [4,4]，所以 Q 也是 [4,4]：
4 个字符 × 每个字符 4 维的 Query。""")

    show("Q = X·W_Qᵀ", Q, row_labels=CHARS,
         note="[4,4]  第 i 行 = 第 i 个字'想找什么'")
    show("K = X·W_Kᵀ", K, row_labels=CHARS,
         note="[4,4]  第 j 行 = 第 j 个字'能提供什么'")
    show("V = X·W_Vᵀ", V, row_labels=CHARS,
         note="[4,4]  第 j 行 = 第 j 个字'被关注时给出的内容'")

    # ---- 打分 ----
    section("A-2", "第二步：S = Q · Kᵀ（相关性 = 点积）")

    S = Q @ K.T

    i, j = T - 1, 1
    terms = " + ".join(
        f"{Q[i][d].item():.0f}×{K[j][d].item():.0f}" for d in range(C)
    )
    print(f"""
这是整个 GPT 里最核心的一步：两个向量越"同向"，点积越大。

    S[{i}][{j}] = q{i} · k{j}
              = {terms}
              = {S[i][j].item():.0f}

注意 S 是 [4,4]，不是 [4]：
每一个"位置对"都有自己的分数，一共 4×4 = 16 个。
这就是为什么注意力的计算量随长度是 O(T²)。""")

    show("S = Q·Kᵀ", S, row_labels=CHARS, col_labels=CHARS,
         note="第 i 行第 j 列 = 第 i 个字 对 第 j 个字 的关注分数（未归一化）")

    # ---- 缩放 ----
    section("A-3", "第三步：除以 √d_k（防止 softmax 饱和）")

    d_k = C
    S_scaled = S / math.sqrt(d_k)

    print(f"""
d_k = 每个头的维度 = {d_k}，√d_k = {math.sqrt(d_k):.3g}

为什么要除？
    假设每个分量是独立的、均值 0 方差 1 的随机数，
    那么 d_k 个分量点积的方差 ≈ d_k。
    d_k = 128 时，分数会比 d_k = 4 时大 √32 ≈ 5.7 倍。
    分数一大，softmax 就变成"几乎 one-hot"：
        exp(30) / (exp(30) + exp(-30)) ≈ 1 - 1e-26
    输出几乎只有一个位置有权重，梯度也随之变成 0 —— 训练就死了。
    除以 √d_k 把方差拉回 1，softmax 才留在"能学习"的区间。""")

    show("S / √d_k", S_scaled, row_labels=CHARS, col_labels=CHARS,
         note="每一行除同一个数，相对大小不变，只是整体被压小")

    # ---- 掩码 ----
    section("A-4", "第四步：因果掩码（把未来变成 -inf）")

    mask = torch.tril(torch.ones(T, T, dtype=torch.double))
    S_masked = S_scaled.masked_fill(mask == 0, float("-inf"))

    print("""
GPT 训练时是"看着前文猜下一个字"。
预测第 2 个字时，绝不能让它看到第 3、4 个字 —— 那是答案。

做法：把上三角（含对角线右侧）全部置为 -inf。
下一步 softmax 里 exp(-inf) = 0，这些位置自然就没有权重了。""")

    show("掩码后的分数", S_masked, row_labels=CHARS, col_labels=CHARS,
         note="上三角 = -inf，表示'不许看'")

    # ---- softmax ----
    section("A-5", "第五步：softmax（每一行变成一个概率分布）")

    row = T - 2          # 用倒数第二行：它看不见最后那个字，掩码的效果才看得见
    finite = S_masked[row][: row + 1]
    exps = [math.exp(v.item()) for v in finite]
    total = sum(exps)

    print(f"""
softmax 就是三步：取指数 → 求和 → 每个除以总和。

以第 {row} 行（"{CHARS[row]}"）为例，它只能看到第 0~{row} 个位置，
第 {row + 1} 个（"{CHARS[row + 1]}"）被掩码挡住了：
""")
    for jj in range(row + 1):
        print(f"    exp({finite[jj].item():7.3f}) = {exps[jj]:10.4f}")
    print("    exp(   -inf) =     0.0000     ← 被挡住的位置，权重必然是 0")
    print(f"    {'-' * 24}")
    print(f"    总和            = {total:10.4f}")
    print()
    for jj in range(row + 1):
        print(f"    权重[{jj}] = {exps[jj]:10.4f} / {total:8.4f} = {exps[jj] / total:.4f}")

    A = torch.softmax(S_masked, dim=-1)

    show("注意力权重 A = softmax(S/√d_k + mask)", A,
         row_labels=CHARS, col_labels=CHARS,
         note="每一行加起来都是 1.000，代表'把注意力怎么分配'")

    print("""
三件亲手算过才会相信的事：

  1) 第 0 行必然是 [1, 0, 0, 0]。
     第一个字只能看见自己，softmax 只有一个有效项，权重只能是 1。

  2) 每一行的和都是 1。
     它是"分配比例"，不是"强度"。想表达"我谁都不看"是做不到的 ——
     这也是后面会讲到的 attention sink（有些头专门盯住第 0 个位置，
     因为"把权重丢给一个没用的位置"是模型唯一能表达"我不关注"的方式）。

  3) 第 i 行永远只有前 i+1 个格子非零。
     这就是"因果"的全部含义，一眼就能看出来。""")

    # ---- 加权求和 ----
    section("A-6", "第六步：O = A · V（按权重把别人的信息搬过来）")

    O = A @ V

    print(f"""
最后一步是把 V 的每一行按权重加起来。

以第 {row} 行（"{CHARS[row]}"）为例：

    o{row} = {' + '.join(f"{A[row][jj].item():.3f}×v{jj}" for jj in range(T))}
""")
    for jj in range(T):
        print(f"          {A[row][jj].item():6.3f} × {[round(v, 1) for v in V[jj].tolist()]}")
    print(f"    {'-' * 60}")
    print(f"          = {[round(v, 3) for v in O[row].tolist()]}")

    show("输出 O = A·V", O, row_labels=CHARS,
         note="[4,4]  第 i 行 = 第 i 个字'看过上下文之后'的新表示")

    print("""
一个重要推论：因为每一行的权重是非负的、加起来等于 1，
所以 O 的每一行都是 V 那几行的**凸组合** ——
它一定落在这些 V 向量围成的"包"里面，不可能跑到外面去。

换句话说：**注意力只做搬运和混合，不创造新方向。**
新方向是后面那个 MLP（Linear → GELU → Linear）造出来的。
这解释了为什么 Transformer 里两个零件都不能少：
    注意力负责"位置之间交换信息"，MLP 负责"在单个位置内部做非线性变换"。""")

    return O


# =========================================================
# 2. 与真实模块对拍
# =========================================================

def part_b_verify(hand_output: torch.Tensor):
    section("B", "对拍：手算结果 vs 04-char-gpt/model.py 的真实模块")

    attn = CausalSelfAttention(n_embd=C, n_head=1, block_size=T, dropout=0.0).double()

    # qkv 是一个 Linear(C, 3C)，一次性算 Q、K、V。
    # 把它的权重按 [W_Q; W_K; W_V] 竖着拼起来，就让这个真实模块
    # 用上了我们手算的那三个矩阵。
    with torch.no_grad():
        attn.qkv.weight.copy_(torch.cat([W_Q, W_K, W_V], dim=0))
        # 输出投影设成单位矩阵：不混合，方便和手算的 O 直接比
        attn.proj.weight.copy_(torch.eye(C))

    with torch.no_grad():
        model_out = attn(X.unsqueeze(0))[0]     # 加一个 batch 维

    diff = (model_out - hand_output).abs().max().item()

    print(f"""
把 W_Q / W_K / W_V 塞进 CausalSelfAttention.qkv，再把 X 喂进去：

    手算 O      最后一行 = {[round(v, 6) for v in hand_output[-1].tolist()]}
    模块输出    最后一行 = {[round(v, 6) for v in model_out[-1].tolist()]}

    最大绝对误差 = {diff:.3e}
""")

    assert diff < 1e-9, "手算和模型不一致，说明哪一步理解错了"
    print("    ✓ 完全一致。也就是说 model.py 第 113~145 行，你已经逐行算过了。")

    print("""
剩下没算的只有两个小东西：

    attn.view(B, T, n_head, head_dim).transpose(1, 2)
        只是把最后一维切成 n_head 份、把 head 挪到前面，不改变任何一个数字。
    A · V 里的矩阵乘法
        和 A-6 手算的是同一个操作，只是批量做。

所以"多头"这件事，本质是把同一套算法并行跑几遍，然后拼起来。""")


# =========================================================
# 3. 多头：为什么 4 个头 ≠ 1 个 4 维头
# =========================================================

def part_c_multi_head():
    section("C", "多头：同一套算法并行跑几遍，每遍看不同的东西")

    n_head = 2
    head_dim = C // n_head      # 每个头只有 2 维

    torch.manual_seed(0)
    attn = CausalSelfAttention(n_embd=C, n_head=n_head, block_size=T, dropout=0.0).double()

    # 初始化时权重是 std=0.02 的随机数，打出来的分数很小，
    # 每个头都会接近"均匀分配"，看不出差别。这里人为放大 2 倍，
    # 模拟"已经训练过、每个头都变得挑剔"的状态。
    # （放得太大反而会看到极端的两个样子：一个只盯自己，一个全盯第 0 个字。）
    with torch.no_grad():
        attn.qkv.weight.mul_(2.0)

    # 复刻一次 forward，但把每个头的注意力矩阵留下来
    with torch.no_grad():
        q, k, v = attn.qkv(X.unsqueeze(0)).split(C, dim=2)
        q = q.view(1, T, n_head, head_dim).transpose(1, 2)   # [1, 2, 4, 2]
        k = k.view(1, T, n_head, head_dim).transpose(1, 2)
        v = v.view(1, T, n_head, head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)   # [1, 2, 4, 4]
        scores = scores.masked_fill(attn.mask[:, :, :T, :T] == 0, float("-inf"))
        A = torch.softmax(scores, dim=-1)

        y = A @ v                                     # [1, 2, 4, 2]
        concat = y.transpose(1, 2).contiguous().view(1, T, C)
        out = attn.proj(concat)[0]

    print(f"""
n_embd = {C}，n_head = {n_head}，所以每个头只有 head_dim = {C} / {n_head} = {head_dim} 维。

关键点：**总维度没变**。
    1 个头  × 4 维 = 4
    2 个头  × 2 维 = 4
    4 个头  × 1 维 = 4

多头不是"看得更多"，而是"用几个不同的子空间各自算一遍"。
每个头有自己的 W_Q、W_K、W_V（就是 qkv 大矩阵里对应的那一段），
所以它们打出的分数矩阵完全不同。
""")

    show(f"头 0 的注意力", A[0, 0], row_labels=CHARS, col_labels=CHARS,
         note="用 2 维子空间算出来的分数")
    show(f"头 1 的注意力", A[0, 1], row_labels=CHARS, col_labels=CHARS,
         note="同一份输入，换一套投影，关注方式就变了")

    print("""
看第 3 行（"习"）：头 0 几乎平均地看四个位置，头 1 明显更偏向第 0 个"我"。
同一份输入、同一个公式，只因为投影矩阵不同，打出的分数就完全不同 ——
这就是"多头"的全部意义：给模型几个互相独立的"观察角度"。
训练时它们会自然分化（`inspect_heads.py` 会在真实模型上验证：
有的头盯着前一个字，有的头盯着句首，有的头几乎什么都看）。

拼回去的过程：

    y0 [4,2]  ┐
              ├─ concat ─→ [4,4] ─ W_O ─→ 输出 [4,4]
    y1 [4,2]  ┘

W_O（proj）是最后一步混合：它决定"把几个头的信息怎么揉在一起"。
没有 W_O 的话，各头的结果只是被并排放着，后面的层没法组合它们。""")

    print(f"    拼接后第一行 = {[round(v, 3) for v in concat[0, 0].tolist()]}")
    print(f"    W_O 之后     = {[round(v, 3) for v in out[0].tolist()]}")

    # 顺便验证：复刻的 forward 和真实 forward 一致
    with torch.no_grad():
        real = attn(X.unsqueeze(0))[0]
    d = (real - out).abs().max().item()
    print(f"\n    复刻 forward 与真实 forward 的最大误差 = {d:.3e}  "
          f"{'✓' if d < 1e-9 else '✗'}")


# =========================================================
# 4. 形状总表
# =========================================================

def part_d_shapes():
    section("D", "形状总表（把这张表记住，比记公式有用）")

    rows = [
        ("X", "[B, T, C]", "输入：B 条序列，每条 T 个字，每个字 C 维"),
        ("qkv 输出", "[B, T, 3C]", "一次线性变换同时算 Q、K、V"),
        ("q / k / v", "各 [B, nh, T, d]", "nh 个头，每头 d = C/nh 维"),
        ("q·kᵀ", "[B, nh, T, T]", "每个头都有一张 T×T 的「谁看谁」表"),
        ("softmax 后", "[B, nh, T, T]", "每行和为 1，上三角为 0"),
        ("A·v", "[B, nh, T, d]", "每个位置汇总成 d 维"),
        ("拼接 + W_O", "[B, T, C]", "回到原维度，可以继续堆下一层"),
    ]

    print()
    print(f"{'张量':<12}{'形状':<22}说明")
    print("-" * 78)
    for name, shape, note in rows:
        print(f"{name:<12}{shape:<22}{note}")

    print(f"""
本项目 T = {T}，C = {C}，nh = 1，所以：
    注意力矩阵是 {T}×{T}，一共 {T * T} 个格子，其中 {T * (T + 1) // 2} 个有效（下三角）。

    真实模型 T = 64、nh = 4 时，一层就有 4 × 64 × 64 = {4 * 64 * 64:,} 个注意力权重，
    4 层合计 {4 * 4 * 64 * 64:,} 个。

    但这 6 万多个数字**一个都不是参数**，全是算出来的中间结果。
    注意力真正可学的只有 3 个投影矩阵（qkv 那一个 3C×C 的矩阵）和输出投影 W_O，
    其余都是数据流过时现场产生的。
    这也解释了为什么上下文越长越慢：中间矩阵按 T² 长大，参数却一个没多。""")


if __name__ == "__main__":
    torch.set_printoptions(precision=3, sci_mode=False)

    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║  阶段三 · 第一课：Self-Attention 逐数字手算                              ║
║                                                                          ║
║  4 个字符「我爱学习」，每个 4 维，1 个注意力头。                         ║
║  全程只用加减乘除和 exp，最后和 04-char-gpt/model.py 对拍。              ║
╚══════════════════════════════════════════════════════════════════════════╝""")

    hand = part_a_single_head()
    part_b_verify(hand)
    part_c_multi_head()
    part_d_shapes()

    print("""
──────────────────────────────────────────────────────────────────────────
下一步：`python inspect_heads.py`
    用《西游记》全本训出来的真实模型，把 4 层 × 4 头 = 16 张注意力图画出来，
    看它们在真实文本上到底学会了关注什么。
──────────────────────────────────────────────────────────────────────────""")
