"""
MyGPT-001 阶段一 · 实验 0：不用神经网络，纯统计也能预测下一个字符

这是理解 Bigram 神经网络之前的"对照组"。

做法极其简单：
    1. 数一遍训练文本里，每个 "前一个字符 -> 下一个字符" 出现了多少次
    2. 除以总数，得到概率 P(下一个 | 当前)
    3. 按这个概率抽样，生成文本

然后你会发现一个惊人的事实：
    我们的 BigramLanguageModel（Embedding + Linear + 梯度下降）
    训练到收敛后，学到的概率分布和这里的统计结果几乎一模一样。

因为 Bigram 神经网络本质上只是"用可微的方式存了一张 bigram 概率表"。
一旦你看懂这一点，就迈过了理解 GPT 的第一道坎：
    神经网络不是魔法，它只是一个可以被梯度下降优化的参数化查找表。

运行：
    python bigram_count.py --prompt 今天 --tokens 60
    python bigram_count.py --show 天        # 查看「天」后面接什么的统计
"""

import argparse
from collections import Counter, defaultdict

import torch


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def count_bigrams(text: str):
    """
    统计相邻字符的出现次数。

    返回：
        counts: dict  "天" -> Counter({"天": 3, "气": 5, ...})
    """
    counts = defaultdict(Counter)
    for prev_ch, next_ch in zip(text[:-1], text[1:]):
        counts[prev_ch][next_ch] += 1
    return counts


def show_table(counts, ch: str, topn: int = 8):
    if ch not in counts:
        print(f"「{ch}」在训练文本中从未作为「前一个字符」出现过。")
        return
    counter = counts[ch]
    total = sum(counter.values())
    print("-" * 46)
    print(f"「{ch}」后面出现过 {total} 次，分布如下：")
    print("-" * 46)
    for next_ch, c in counter.most_common(topn):
        p = c / total
        bar = "█" * max(1, int(p * 40))
        print(f"  {next_ch:<4} {c:>4} 次  {p * 100:6.2f}%  {bar}")
    print()


def generate_from_counts(counts, start: str, tokens: int, temperature: float = 1.0):
    """
    纯统计版生成：每一步都按条件概率抽样。

    temperature 在这里的做法：对概率开 1/T 次方后重新归一化。
        这是"温度"最原始的定义，和 softmax(logits / T) 是同一件事，
        因为 softmax 之前的 logits 就是对数概率（log-count）。
    """
    out = [start]
    current = start
    for _ in range(tokens):
        if current not in counts:
            break  # 没见过的字符，统计模型无法继续
        counter = counts[current]
        chars = list(counter.keys())
        probs = torch.tensor([counter[c] for c in chars], dtype=torch.float)

        if temperature != 1.0:
            probs = probs.pow(1.0 / max(temperature, 1e-6))
        probs = probs / probs.sum()

        idx = torch.multinomial(probs, 1).item()
        current = chars[idx]
        out.append(current)
    return "".join(out)


def main():
    parser = argparse.ArgumentParser(description="纯统计版 Bigram 模型（不训练神经网络）")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--prompt", default="今天")
    parser.add_argument("--tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--show", default=None, help="查看某个字符的后续分布")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    text = load_text(args.data)
    counts = count_bigrams(text)

    n_pairs = sum(sum(c.values()) for c in counts.values())
    print("=" * 46)
    print("纯统计 Bigram（MLE 极大似然估计，无神经网络）")
    print("=" * 46)
    print(f"文本长度    : {len(text)}")
    print(f"唯一字符数  : {len(set(text))}")
    print(f"bigram 总数 : {n_pairs}")
    print(f"唯一 bigram : {sum(len(c) for c in counts.values())}")
    print("=" * 46)

    if args.show:
        show_table(counts, args.show)
        return

    # 展示起始字符的分布，方便和神经网络的结果对照
    if args.prompt:
        show_table(counts, args.prompt[-1])

    print(f"生成（temperature={args.temperature}）：")
    print("  " + generate_from_counts(counts, args.prompt[-1], args.tokens, args.temperature))
    print()
    print("提示：把这段结果和 `python generate.py --show-dist --prompt "
          f"{args.prompt}` 的输出对比，你会发现两个概率分布几乎一样。")


if __name__ == "__main__":
    main()
