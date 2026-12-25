"""数据集：把整段语料编码成一维 id 序列，随机切窗口构造 (输入, 目标)。

训练样本的构造方式和 04-char-gpt 一样：
    语料 → encode → [id0, id1, id2, ...]
    随机取起点 i：
        x = ids[i   : i+T]     模型看到的上下文
        y = ids[i+1 : i+T+1]   每个位置的「下一个字」就是正确答案
模型对 x 的每个位置输出一个词表大小的分布，交叉熵就是负 log(正确字的概率)。

语料只有一千多字，所以：
    - 90% 做训练集，10% 做验证集；
    - 验证集在这里很快会「越训越差」——这是过拟合的正常现象，
      正好和之前语料规模实验里的「背书临界点」呼应。
"""

import torch

from tokenizer import CharTokenizer


def load_ids(data_path: str, tokenizer: CharTokenizer) -> torch.Tensor:
    with open(data_path, encoding="utf-8") as f:
        text = f.read()
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def split_train_val(ids: torch.Tensor, val_ratio: float = 0.1):
    n = int(len(ids) * (1 - val_ratio))
    return ids[:n], ids[n:]


def get_batch(ids: torch.Tensor, batch_size: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """从 id 序列里随机取 batch_size 个长度为 block_size 的窗口。"""
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,))
    x = torch.stack([ids[i : i + block_size] for i in starts])
    y = torch.stack([ids[i + 1 : i + block_size + 1] for i in starts])
    return x, y
