"""
MyGPT-001 阶段一：字符级 Bigram 神经语言模型

这个文件只做一件事：定义模型结构。

模型非常小，只有两层：

    字符 ID  --Embedding-->  向量  --Linear-->  每个字符的分数(Logits)

它有 2 个可训练参数矩阵：
    embedding.weight : [vocab_size, embedding_dim]
    linear.weight    : [vocab_size, embedding_dim]
    linear.bias      : [vocab_size]

阅读顺序建议：
    1. 先看 BigramLanguageModel.__init__ 理解两个层
    2. 再看 forward 理解「[B] -> [B, V]」的形状变化
    3. 最后看 generate 理解推理时如何一个字符一个字符地往外吐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    """
    字符级 Bigram 神经语言模型。

    输入：
        idx: 字符 ID。形状 [batch_size] 或 [batch_size, seq_len]

    输出：
        logits: 下一个字符的预测分数（未归一化）。
                形状 [batch_size, vocab_size] 或 [batch_size, seq_len, vocab_size]

    为什么叫 Bigram？
        因为它只看「前一个字符」来预测「下一个字符」。
        数学上就是一个 条件概率表：P(下一个字符 | 当前字符)。
        神经网络版的 Bigram，本质上是在用梯度下降「学出」这张表，
        而不是像 bigram_count.py 那样直接数出来。
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 16):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # ---- 第 1 层：Embedding（查表）----
        # 内部就是一个 [vocab_size, embedding_dim] 的矩阵。
        # 输入字符 ID = 第几行，输出就是把那一行「整行取出来」。
        # 例如 vocab_size=100, embedding_dim=16：
        #     今 (id=0) -> [ 0.12, -0.31,  0.51, ...,  0.18]   共 16 个数
        #     天 (id=1) -> [-0.22,  0.45,  0.11, ...,  0.76]
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )

        # ---- 第 2 层：Linear（打分）----
        # 把 16 维向量映射成 vocab_size 个分数。
        # 每个分数代表「模型认为下一个字符是该字符」的倾向有多强。
        self.linear = nn.Linear(
            in_features=embedding_dim,
            out_features=vocab_size,
        )

        # 参数初始化。这一步不是必须的，但能让训练更稳。
        # std=0.02 让初始 logits 接近 0，
        # 于是初始 loss ≈ ln(vocab_size)，训练曲线会从这条水平线开始往下掉。
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: LongTensor

            形状 [B]        -> 返回 [B, V]       （训练时用，每个样本 1 个字符）
            形状 [B, T]     -> 返回 [B, T, V]    （为后面阶段预留，T 个字符各算一次）
        """
        emb = self.embedding(idx)        # [B] -> [B, E]        或 [B, T] -> [B, T, E]
        logits = self.linear(emb)        # [B, E] -> [B, V]     或 [B, T, E] -> [B, T, V]
        return logits

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = None,
    ) -> torch.Tensor:
        """
        自回归生成：每次预测 1 个字符，把它接到序列末尾，再预测下一个。

        idx: LongTensor，形状 [B, T]，是「提示词」已经编码好的字符 ID。
        返回: LongTensor，形状 [B, T + max_new_tokens]

        temperature 的作用：
            先把 logits 除以 temperature，再 softmax。
              temperature < 1  -> 分布更尖锐，模型更"保守"，爱选高分字符（容易重复）
              temperature = 1  -> 原始分布
              temperature > 1  -> 分布更平坦，更随机，容易胡说
        top_k 的作用：
            只保留分数最高的 k 个字符参与采样，把长尾的离谱字符直接砍掉。
        """
        self.eval()

        for _ in range(max_new_tokens):
            # 关键：Bigram 的"上下文"只有 1 个字符，所以只取最后一个。
            # 后面阶段改成 Transformer，这里会换成 idx[:, -block_size:]。
            idx_cond = idx[:, -1:]                  # [B, 1]

            logits = self(idx_cond)[:, -1, :]       # [B, V]
            logits = logits / max(temperature, 1e-8)

            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                top_values = torch.topk(logits, k).values        # [B, k]
                threshold = top_values[:, -1].unsqueeze(-1)      # [B, 1]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            probs = F.softmax(logits, dim=-1)                     # [B, V] 概率
            idx_next = torch.multinomial(probs, num_samples=1)    # [B, 1] 按概率抽 1 个
            idx = torch.cat([idx, idx_next], dim=1)               # [B, T+1]

        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
