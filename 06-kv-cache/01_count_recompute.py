"""
第一课：把 generate() 的重复计算数出来

这个实验不改动模型，也不实现 KV cache。它只做一件事：
给 CausalSelfAttention.forward 装一个计数器，然后看 generate() 生成 N 个字时，
到底把 qkv 投影重复算了多少次。

读完之后你会看到：
    现在的 generate()  = 每吐一个字，就把整段上文重新过一遍
    理想的 KV cache   = 提示词过一遍，之后每个新字只过 1 个位置

运行（在 06-kv-cache 目录下）：
    ..\\.venv\\Scripts\\python.exe 01_count_recompute.py

预期：模型配置 4 层 / 4 头 / 128 维，生成 12 个字时，
      当前 qkv 行数约为理想值的 7 倍。
"""

import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CHAR_GPT = os.path.join(HERE, "..", "04-char-gpt")
CKPT = os.path.join(CHAR_GPT, "checkpoints", "gpt.pt")

sys.path.insert(0, CHAR_GPT)

from model import CausalSelfAttention, GPT
from tokenizer import CharTokenizer


PROMPT = "人工智能"
NEW_TOKENS = 12
SEED = 42


def load_model():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = GPT(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def instrument(model):
    """给每一层的注意力装上计数器，记录每次 forward 处理了多少行。"""
    stats = {"calls": 0, "rows": 0, "by_layer": []}
    original_forward = CausalSelfAttention.forward

    def counted_forward(self, x):
        stats["calls"] += 1
        stats["rows"] += x.shape[1]
        stats["by_layer"].append(x.shape[1])
        return original_forward(self, x)

    CausalSelfAttention.forward = counted_forward
    return stats, original_forward


def main():
    torch.manual_seed(SEED)

    model, tokenizer, ckpt = load_model()
    prompt_ids, _ = tokenizer.encode_lenient(PROMPT)
    if not prompt_ids:
        raise ValueError("提示词字符都不在词表里，请换一个提示词")

    idx = torch.tensor([prompt_ids], dtype=torch.long)
    stats, original_forward = instrument(model)

    started = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=NEW_TOKENS,
            temperature=0.8,
            top_k=20,
        )
    elapsed = time.perf_counter() - started

    CausalSelfAttention.forward = original_forward

    n_layer = ckpt["model_config"]["n_layer"]
    t0 = len(prompt_ids)
    current_rows = stats["rows"]
    ideal_rows = n_layer * (t0 + NEW_TOKENS)

    print("=" * 64)
    print("generate() 重复计算计数器")
    print("=" * 64)
    print(f"模型            : {n_layer} 层 / {ckpt['model_config']['n_head']} 头 / "
          f"{ckpt['model_config']['n_embd']} 维")
    print(f"提示词          : {PROMPT}（{t0} 个字符）")
    print(f"新生成          : {NEW_TOKENS} 个字符")
    print(f"生成结果        : {tokenizer.decode(out[0].tolist())}")
    print("-" * 64)
    print(f"注意力 forward 调用次数 : {stats['calls']}")
    print(f"  理论值                 = {NEW_TOKENS} 次生成 × {n_layer} 层 = {NEW_TOKENS * n_layer}")
    print(f"每层实际处理的行数序列  : {stats['by_layer'][:n_layer]} ...")
    print(f"当前 qkv 处理总行数     : {current_rows}")
    print(f"理想 KV cache 总行数    : {n_layer} × ({t0} + {NEW_TOKENS}) = {ideal_rows}")
    print(f"重复倍率                : {current_rows / ideal_rows:.2f}×")
    print(f"本次耗时                : {elapsed * 1000:.0f} ms（CPU，仅作量级参考）")
    print("-" * 64)
    print("为什么会差这么多？")
    print("  现在：第 i 个新字会把 0..i 的所有位置重新投影成 Q/K/V。")
    print("  但因果掩码保证旧位置的 K/V 永远不会变，重算纯属浪费。")
    print("  下一步：把每层的 K/V 缓存下来，只给新字算 1 行 K/V。")


if __name__ == "__main__":
    main()
