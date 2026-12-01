"""
MyGPT-002 阶段二：把文本变成训练样本

这一层解决两个问题：

1. 数据怎么切？
      整篇文本 -> 编码成一条长数字序列 -> 前面 90% 训练、最后 10% 验证。
      必须按顺序切，不能随机打乱：语言模型如果随机切，
      验证集里的句子会有大量片段在训练集里原样出现过。

2. 一条训练样本长什么样？
      从序列里随便挑一个起点 i，取连续 block_size 个字符作为输入 x，
      再取「往右挪一位」的同一段作为目标 y：

          x: [10, 20, 30, 40]
          y: [20, 30, 40, 50]

      一行数据里就同时包含了 4 个训练任务：
          10         -> 20
          10, 20     -> 30
          10, 20, 30 -> 40
      这就是 Next Token Prediction，标签不需要人工标注，
      文本自己就是标签。
"""

import torch

from tokenizer import CharTokenizer


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_dataset(path: str, val_ratio: float = 0.1):
    """
    读文本 -> 建词表 -> 编码 -> 切分。

    返回：
        text        原始文本（打印信息用）
        tokenizer   字符级分词器
        train_data  训练用数字序列，LongTensor [N]
        val_data    验证用数字序列，LongTensor [M]
    """
    text = load_text(path)

    if len(text) < 32:
        raise ValueError(f"训练文本太短（{len(text)} 个字符），至少需要 32 个字符。")

    tokenizer = CharTokenizer(text=text)

    # 编码成一条一维长序列，例如 tensor([10, 20, 20, 30, ...])
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n_train = int(len(data) * (1.0 - val_ratio))
    n_train = max(1, min(n_train, len(data) - 1))

    train_data = data[:n_train]
    val_data = data[n_train:]

    return text, tokenizer, train_data, val_data


def get_batch(data: torch.Tensor,
              batch_size: int,
              block_size: int,
              device,
              generator=None):
    """
    随机抽一个 batch。

    参数：
        data       一维长序列
        batch_size 这一个 batch 有几条样本
        block_size 每条样本有多长（也就是模型能看多远）
        generator  可选的随机数发生器，评估时固定它可以让结果可复现

    返回：
        x  [B, T]  输入
        y  [B, T]  目标（x 往右挪一位）

    为什么要随机起点？
        文本是连续的，如果每次都从头开始切，模型只会见到固定的切法。
        随机起点相当于让模型从不同位置、不同上下文里学习。
    """
    # 需要 block_size + 1 个字符，才能同时拿到 x 和 y
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"数据长度 {len(data)} 太短，至少需要大于 block_size + 1 = {block_size + 1}"
        )

    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)

    # stack 把 B 条 [T] 的切片拼成 [B, T]
    x = torch.stack([data[i:i + block_size] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts.tolist()])

    return x.to(device), y.to(device)
