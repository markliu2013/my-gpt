"""
MyGPT-002 补充实验：模型到底是在"背"，还是在"学"？

这个脚本回答一个很自然的问题：
    生成的文字和训练语料一模一样，那它是不是就是一张查找表？

做法：换几种"语料里没有的开头"，看模型还能不能接下去，
      再统计生成结果里有多少片段是真的在语料中原样出现过。

运行：
    python probe.py
    python probe.py --temperature 0.2      # 更贪婪，更接近"背"
    python probe.py --model checkpoints/long/gpt.pt --corpus data/dataset_long.txt
"""

import argparse
import os

import torch

from model import GPT
from tokenizer import CharTokenizer


def load(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, CharTokenizer.from_dict(ckpt["tokenizer"]), ckpt


def coverage(text: str, corpus: str, n: int = 8):
    """
    统计 text 里的 n 字片段有多少能在语料中原样找到。

    100% = 逐字复读
    0%    = 完全是新组合
    """
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    if not grams:
        return 0, 0
    hit = sum(1 for g in grams if g in corpus)
    return hit, len(grams)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/gpt.pt")
    p.add_argument("--corpus", default="data/dataset.txt")
    p.add_argument("--tokens", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ckpt = load(args.model, device)
    corpus = open(args.corpus, encoding="utf-8").read()

    print("=" * 70)
    print(f"模型 {args.model} | 参数量 {model.num_parameters(non_embedding=False):,}")
    print(f"语料 {args.corpus}（{len(corpus)} 字符）| temperature={args.temperature}")
    print("=" * 70)
    print("四个提示词，前两个在语料里出现过，后两个是语料中不存在的组合：")
    print()

    # 这些提示词是故意挑的：前两行是语料原句的开头/中段，
    # 后两行是把两个不同句子的片段拼在一起 —— 语料里绝对不存在。
    prompts = [
        "人工智能",
        "可以通过数据",
        "深度学习正在",
        "语言模型可以处理",
    ]

    torch.manual_seed(args.seed)

    for prompt in prompts:
        ids, skipped = tokenizer.encode_lenient(prompt)
        if skipped or not ids:
            print(f"[跳过] 提示词 {prompt} 含词表外字符")
            continue

        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        text = tokenizer.decode(out[0].tolist())
        cont = text[len(prompt):]

        hit, total = coverage(cont, corpus)
        exact = cont in corpus

        # 关键的一步：检查"提示词 + 续写开头"这个接缝在语料里有没有。
        # 如果提示词本身是语料里没有的组合，接缝也一定是新的 ——
        # 那就证明它不是"检索整句"，而是在逐字往下猜。
        junction = (prompt + cont[:6]) in corpus

        print(f"提示词「{prompt}」  在语料中：{'有' if prompt in corpus else '没有'}")
        print("  续写: " + cont.replace("\n", " ⏎ "))
        print(f"  整段原样出现在语料里: {'是' if exact else '否'}")
        print(f"  8 字片段命中语料: {hit}/{total}（{hit / max(1, total):.0%}）")
        print(f"  接缝（提示词+续写前 6 字）在语料中: {'有' if junction else '没有 ← 新造的'}")
        print()


if __name__ == "__main__":
    main()
