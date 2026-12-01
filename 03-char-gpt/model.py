"""
MyGPT-002 阶段二：从零实现一个字符级 GPT（Decoder-only Transformer）

这个文件是整个项目最重要的部分。所有组件都是自己写的，
只借用 PyTorch 的「矩阵乘法 + 自动求导 + 参数容器」这些基础能力。

阅读顺序（也是数据流的顺序）：

    字符 ID  [B, T]
        ↓ token_embedding + position_embedding + dropout
    向量     [B, T, C]
        ↓ Block × N（每层 = 归一化 → 因果自注意力 → 残差 → 归一化 → 前馈 → 残差）
    向量     [B, T, C]
        ↓ LayerNorm
    向量     [B, T, C]
        ↓ lm_head（Linear: C -> vocab_size）
    logits   [B, T, V]   ← 每个位置都在猜"下一个字符"

形状速查（B=batch, T=上下文长度, C=向量维度, V=词表大小）：
    输入 idx      [B, T]
    token 向量    [B, T, C]
    注意力分数    [B, n_head, T, T]     ← 每一对位置之间都有一个分数
    输出 logits   [B, T, V]
    loss          标量
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. LayerNorm：把每个位置的向量重新标准化
# =========================================================

class LayerNorm(nn.Module):
    """
    为什么需要它？
        网络一层层堆下去，每层输出的数值范围会不受控地变大或变小，
        训练就会变得不稳定。LayerNorm 在每一层之前把向量拉回
        「均值 0、方差 1」，再乘上可学习的缩放 weight、加上 bias。

    和 BatchNorm 的区别：
        BatchNorm 是跨样本统计，依赖 batch 大小；
        LayerNorm 只在单个位置的 C 个维度上统计，和 batch 无关，
        所以序列模型几乎都用 LayerNorm。
    """

    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))    # 可学习的缩放 γ
        self.bias = nn.Parameter(torch.zeros(ndim))     # 可学习的平移 β
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在最后一维（C 维）上算均值和方差
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


# =========================================================
# 2. 因果多头自注意力：GPT 的核心
# =========================================================

class CausalSelfAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax(QKᵀ / √d_k) V

    四个步骤：
        1. QKᵀ          —— 每一对位置算一次点积，得到「相关性」
        2. / √d_k       —— 缩放，避免点积过大导致 softmax 饱和、梯度消失
        3. softmax      —— 把分数变成权重（每一行的和 = 1）
        4. 乘 V 求和    —— 按权重把其他位置的信息汇总到当前位置

    三个向量分别回答三个问题：
        Q（Query）我当前想找什么信息？
        K（Key）  我能提供什么信息？
        V（Value）如果关注我，你能拿到什么？

    为什么叫「Causal」？
        GPT 是逐字生成的，预测第 t 个字符时只能看 0..t，不能看未来。
        所以用一个下三角矩阵做掩码：未来位置的分数置为 -inf，
        经过 softmax 后权重自动变成 0。
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()

        if n_embd % n_head != 0:
            raise ValueError(f"n_embd({n_embd}) 必须能被 n_head({n_head}) 整除")

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # 一个 Linear 一次性算出 Q、K、V，比三个 Linear 快
        # 输入 [B,T,C] -> 输出 [B,T,3C]，再 split 成三份
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)

        # 多头拼接后的输出投影，让不同头的信息混合
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # 因果掩码：下三角为 1（可见），上三角为 0（不可见）
        # 形状 [block_size, block_size]，注册成 buffer 会跟着模型搬到 GPU
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        if T > self.mask.size(-1):
            raise ValueError(f"序列长度 {T} 超过 block_size {self.mask.size(-1)}")

        # ---- 1) 算 Q、K、V ----
        q, k, v = self.qkv(x).split(C, dim=2)          # 各 [B, T, C]

        # ---- 2) 拆成多头：[B, T, C] -> [B, n_head, T, head_dim] ----
        # 为什么要拆？一个头只能学一种"关注方式"，
        # 多个头可以同时关注近处、远处、同类字符等不同模式。
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # ---- 3) 相关性打分 + 缩放 ----
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # [B, nh, T, T]

        # ---- 4) 因果掩码：把"未来"的分数变成 -inf ----
        # 注意这里按 T 切片，所以训练时用较短上下文也能正常工作
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        # ---- 5) softmax 变成权重，再按权重汇总 V ----
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v                                   # [B, nh, T, head_dim]

        # ---- 6) 多头拼回去，再过输出投影 ----
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y


# =========================================================
# 3. 前馈网络：对每个位置单独做一次"升维 -> 激活 -> 降维"
# =========================================================

class MLP(nn.Module):
    """
    Linear(C -> 4C) -> GELU -> Linear(4C -> C)

    注意力负责「在位置之间搬运信息」，
    前馈网络负责「在单个位置内部做非线性变换」。
    两者分工不同，缺一不可。
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


# =========================================================
# 4. Transformer Block：注意力 + 前馈 + 两个残差
# =========================================================

class Block(nn.Module):
    """
    Pre-LN 结构（GPT-2 之后的标准写法）：

        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    残差 x + f(x) 的作用：
        让梯度有一条"高速公路"直接回到浅层。
        没有它，堆十几层之后梯度会消失，深层网络根本训不动。
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# =========================================================
# 5. GPT：把上面所有零件组装成语言模型
# =========================================================

class GPT(nn.Module):

    def __init__(self,
                 vocab_size: int,
                 block_size: int = 64,
                 n_layer: int = 4,
                 n_head: int = 4,
                 n_embd: int = 128,
                 dropout: float = 0.1):
        super().__init__()

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd

        # ---- 输入层：两个 Embedding 相加 ----
        # token_embedding：这个字符是什么       [V, C]
        # position_embedding：这个字符在第几位   [block_size, C]
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

        # ---- 主体：N 个 Transformer Block ----
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])

        # ---- 输出层 ----
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.apply(self._init_weights)

        # GPT-2 的技巧：残差分支上的投影层按 1/√(2N) 缩小初始化，
        # 否则层数一多，残差累加会让数值越来越大。
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        idx     [B, T]  输入的字符 ID
        targets [B, T]  正确答案（就是 idx 往右挪一位），训练时给，推理时不给

        返回 (logits, loss)：
            logits  [B, T, V]
            loss    标量，targets 为 None 时返回 None
        """
        B, T = idx.shape

        if T > self.block_size:
            raise ValueError(f"输入长度 {T} 超过 block_size {self.block_size}")

        # ---- 1) 字符向量 + 位置向量 ----
        tok = self.token_embedding(idx)                          # [B, T, C]
        pos_ids = torch.arange(T, device=idx.device)
        pos = self.position_embedding(pos_ids)                   # [T, C]
        x = self.dropout(tok + pos)                              # [B, T, C] 广播相加

        # ---- 2) 一层层 Transformer ----
        for block in self.blocks:
            x = block(x)

        # ---- 3) 归一化 + 投影到词表维度 ----
        x = self.ln_f(x)
        logits = self.lm_head(x)                                 # [B, T, V]

        # ---- 4) 算损失 ----
        loss = None
        if targets is not None:
            # 把 [B, T, V] 拉平成 [B*T, V]，把 [B, T] 拉平成 [B*T]，
            # 交叉熵就会对 B*T 个位置分别算 -log(正确字符的概率)，再取平均。
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )

        return logits, loss

    # -----------------------------------------------------
    # 生成：一个字符一个字符地往外吐
    # -----------------------------------------------------

    @torch.no_grad()
    def generate(self,
                 idx: torch.Tensor,
                 max_new_tokens: int = 100,
                 temperature: float = 1.0,
                 top_k: int = None,
                 top_p: float = None) -> torch.Tensor:
        """
        idx            [B, T]  提示词（已编码）
        max_new_tokens 生成多少个字符
        返回           [B, T + max_new_tokens]

        temperature：先除再 softmax
            < 1  分布更尖，模型更保守，容易重复
            = 1  原始分布
            > 1  分布更平，更随机，容易胡说

        top_k：只保留分数最高的 k 个字符
        top_p：只保留累计概率达到 p 的那一小撮字符（nucleus sampling）
        """
        self.eval()

        for _ in range(max_new_tokens):
            # 上下文最多只能有 block_size 个字符，超了就截掉最前面的
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                      # 只关心最后一个位置的预测 [B, V]

            # ---- 温度 ----
            logits = logits / max(temperature, 1e-8)

            # ---- top-k ----
            if top_k is not None and 0 < top_k < logits.size(-1):
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))

            # ---- top-p ----
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)

                # 累计概率超过 p 之后（第一个位置除外）全部丢掉
                remove = cumulative - probs > top_p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

                # 还原回原来的顺序
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

            # ---- 采样 ----
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)      # [B, 1]
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def num_parameters(self, non_embedding: bool = True) -> int:
        """
        统计参数量。
        non_embedding=True 时不计入两个 Embedding，
        这样比较不同 block_size / 词表大小时的"模型本体"更有意义。
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_embedding.weight.numel()
            n -= self.position_embedding.weight.numel()
        return n


# =========================================================
# 6. 自检：直接运行这个文件，看看形状和参数量
# =========================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    vocab_size, B, T = 50, 2, 8
    model = GPT(vocab_size=vocab_size, block_size=T, n_layer=2, n_head=2, n_embd=32, dropout=0.0)

    idx = torch.randint(0, vocab_size, (B, T))
    print("输入 idx          :", tuple(idx.shape))

    tok = model.token_embedding(idx)
    print("token embedding   :", tuple(tok.shape), "  每个字符 -> 32 维向量")

    pos = model.position_embedding(torch.arange(T))
    print("position embedding:", tuple(pos.shape), "  每个位置 -> 32 维向量")

    logits, loss = model(idx, targets=idx)
    print("logits            :", tuple(logits.shape), "  每个位置对 50 个字符打分")
    print("loss              :", round(loss.item(), 4), "  随机初始化时应接近 ln(50) =", round(math.log(vocab_size), 4))

    out = model.generate(idx[:1, :2], max_new_tokens=5, temperature=1.0, top_k=10)
    print("generate 输出      :", tuple(out.shape), "  2 个提示字符 + 5 个新字符")

    print("模型本体参数量     :", f"{model.num_parameters():,}")
