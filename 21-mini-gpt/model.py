"""mini-gpt：手写的 LLaMA 简化版（Decoder-only Transformer）

和 04-char-gpt 里的经典 GPT 比，只有三处「现代化」差异，
其它（Embedding → N 个 Block → 归一化 → 输出头 → 逐位置预测下一个字）完全一样：

    经典 GPT（04）          本模型（对齐 LLaMA / llama.cpp）
    ─────────────────────────────────────────────────
    LayerNorm               RMSNorm        不减均值、无 bias，只按均方根缩放
    可学习位置 Embedding     RoPE 旋转位置编码  不给位置学向量，而是按角度旋转 Q/K
    GELU 两层 MLP            SwiGLU 三层 MLP   多一个「门」：down(silu(gate(x)) * up(x))

为什么换成 LLaMA 风格？
    导出环节要走 llama.cpp / Ollama，它们对 LLaMA 架构支持最好
    （字符级中文分词在 GGUF 里用 llama 的 BPE 才能原样装下）。
    这三个部件也正是「理解现代 LLM」路线图里的内容，顺手学掉。

数据流（B=batch, T=上下文长度, C=向量维度, V=词表大小, H=头数, D=每头维度=C/H）：
    字 id      [B, T]
    ↓ token_embedding                    [B, T, C]
    ↓ Block × N：x = x + Attention(RMSNorm(x));  x = x + MLP(RMSNorm(x))
    ↓ RMSNorm                            [B, T, C]
    ↓ lm_head（与 token_embedding 共享权重）       [B, T, V]
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. RMSNorm：LayerNorm 的简化版
# =========================================================

class RMSNorm(nn.Module):
    """
    LayerNorm：x = (x - 均值) / 标准差 * γ + β
    RMSNorm ：x = x / sqrt(mean(x²) + eps) * γ

    少了「减均值」和「平移 β」，实验效果几乎不变，计算更省，
    所以 LLaMA 之后的模型几乎都用它。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习的缩放 γ
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * norm)


# =========================================================
# 2. RoPE：旋转位置编码
# =========================================================

def build_rope_cache(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    预先算好每个位置、每个维度对用到的 cos/sin 角度。

    角度怎么来：第 i 对维度的角频率是 1 / theta^(2i/head_dim)，
    位置 t 的角度就是 t * 角频率——维度越靠后转得越慢，
    这样「相对距离」就编进了 Q·K 的点积里。

    返回 cos, sin，形状都是 [max_len, head_dim // 2]。
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, inv_freq)          # [T, hd/2]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    把 [B, H, T, D] 的 Q 或 K 按位置旋转。

    把 D 维切成前后两半 (x1, x2)，每一对 (x1[i], x2[i]) 看作一个二维向量，
    旋转 θ 角（θ 由位置和维度决定）：
        x1' = x1·cosθ - x2·sinθ
        x2' = x2·cosθ + x1·sinθ
    这种「前半/后半配对」的写法叫 NeoX 风格，
    和 HuggingFace 的 Llama、llama.cpp 导出的约定一致——
    这是本模型能无损转进 GGUF 的关键细节之一。
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat([-x2, x1], dim=-1)                    # rotate_half
    cos = torch.cat([cos, cos], dim=-1)[None, None, :, :] # [1, 1, T, D]
    sin = torch.cat([sin, sin], dim=-1)[None, None, :, :]
    return x * cos + rot * sin


# =========================================================
# 3. 因果多头自注意力（和 04 一样，外加 RoPE）
# =========================================================

class CausalSelfAttention(nn.Module):
    """
    与 04 的区别只有两点：
        1. Q/K 在算点积之前先过 RoPE，让注意力分数带上位置信息；
        2. Q、K、V、输出分成四个 Linear（不用合并的 qkv），
           是为了权重名字能和 LLaMA 标准一一对应，方便导出。
    核心公式不变：softmax(QKᵀ/√D + 因果掩码) V
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.o = nn.Linear(n_embd, n_embd, bias=False)

        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # RoPE 只作用在 Q 和 K 上（位置信息只影响「谁看谁」，V 原样搬运内容）
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o(y)


# =========================================================
# 4. SwiGLU 前馈网络
# =========================================================

class MLP(nn.Module):
    """
    04：fc2(GELU(fc1(x)))          —— 两个矩阵
    本模型：down(silu(gate(x)) * up(x)) —— 三个矩阵

    gate 分支经过 silu 后充当「阀门」，逐维决定 up 分支的信息放多少过去。
    多一个矩阵换来更强的表达能力，是 LLaMA 系列的标准前馈。
    """

    def __init__(self, n_embd: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(n_embd, hidden, bias=False)
        self.up = nn.Linear(n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# =========================================================
# 5. Transformer Block：和 04 相同的 Pre-Norm + 残差结构
# =========================================================

class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, ffn_hidden: int, rms_eps: float):
        super().__init__()
        self.ln1 = RMSNorm(n_embd, rms_eps)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = RMSNorm(n_embd, rms_eps)
        self.mlp = MLP(n_embd, ffn_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


# =========================================================
# 6. MiniGPT：组装
# =========================================================

class MiniGPT(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 block_size: int = 64,
                 n_layer: int = 2,
                 n_head: int = 2,
                 n_embd: int = 64,
                 ffn_hidden: int = 256,
                 rope_theta: float = 10000.0,
                 rms_eps: float = 1e-6):
        super().__init__()

        # 配置原样保存下来，存 checkpoint、导出 GGUF 时都要用
        self.cfg = dict(vocab_size=vocab_size, block_size=block_size,
                        n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                        ffn_hidden=ffn_hidden, rope_theta=rope_theta, rms_eps=rms_eps)
        self.block_size = block_size
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, ffn_hidden, rms_eps)
            for _ in range(n_layer)
        ])
        self.ln_f = RMSNorm(n_embd, rms_eps)

        # 输出层与输入 Embedding 共享权重（weight tying）：
        # 既省一半词表参数，也让「输入表示」和「输出打分」互相约束，小模型常用。
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        # RoPE 的 cos/sin 提前算好整个 block_size，前向时按 T 切片
        cos, sin = build_rope_cache(n_embd // n_head, block_size, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)  # 不是参数，不进 checkpoint
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"输入长度 {T} 超过 block_size {self.block_size}")

        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]

        x = self.token_embedding(idx)          # [B, T, C]
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)               # [B, T, V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    # -----------------------------------------------------
    # 逐字生成（和 04 相同的自回归循环 + temperature / top-k / top-p）
    # -----------------------------------------------------

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 100,
                 temperature: float = 1.0, top_k: int = None, top_p: float = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None and 0 < top_k < logits.size(-1):
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                remove = torch.cumsum(probs, dim=-1) - probs > top_p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =========================================================
# 7. 自检：python model.py
# =========================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    vocab_size, B, T = 50, 2, 8
    model = MiniGPT(vocab_size=vocab_size, block_size=T, n_layer=2, n_head=2, n_embd=32, ffn_hidden=128)

    idx = torch.randint(0, vocab_size, (B, T))
    logits, loss = model(idx, targets=idx)
    print("输入 idx :", tuple(idx.shape))
    print("logits   :", tuple(logits.shape), " 每个位置对 50 个字打分")
    print("loss     :", round(loss.item(), 4), " 随机初始化时应接近 ln(50) =", round(math.log(vocab_size), 4))

    out = model.generate(idx[:1, :2], max_new_tokens=5, temperature=1.0, top_k=10)
    print("generate :", tuple(out.shape), " 2 个提示字 + 5 个新字")
    print("参数量   :", f"{model.num_parameters():,}")
    print("OK：模型自检通过")
