"""
MyGPT-002 阶段二：用训练好的字符级 GPT 生成文字

运行：
    python generate.py                                   # 默认提示词「人工智能」
    python generate.py --prompt 模型通过                 # 换提示词
    python generate.py --temperature 0.3                 # 更保守，容易重复
    python generate.py --temperature 1.2 --top-k 10      # 更随机
    python generate.py --num 3                           # 生成 3 段对比
    python generate.py --show-dist                       # 看下一个字符的概率分布

生成过程（自回归）：
    提示词 -> 模型 -> 下一个字符 -> 接到末尾 -> 再预测 -> ...
    每生成一个字，上下文都变长一点，模型看到的"前文"也越来越多。
"""

import argparse
import os

import torch
import torch.nn.functional as F

from model import GPT
from tokenizer import CharTokenizer


def load_model(path: str, device):
    """从 checkpoint 还原 模型 + 词表 + 训练信息。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到模型文件 {path}，请先运行 python train.py")

    ckpt = torch.load(path, map_location=device, weights_only=True)

    model = GPT(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


@torch.no_grad()
def show_distribution(model: GPT, tokenizer: CharTokenizer, prompt_ids: list, device, topn: int = 8):
    """
    把模型最后一层的输出摊开看：
    给定这段上下文，它认为下一个字符是谁、概率多少。

    这是理解"模型到底学到了什么"最直接的方式 ——
    不用看生成结果靠猜，直接看概率。
    """
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    idx = idx[:, -model.block_size:]

    logits, _ = model(idx)
    probs = F.softmax(logits[0, -1], dim=-1)

    top_probs, top_ids = torch.topk(probs, min(topn, probs.numel()))
    print("-" * 48)
    print(f"上下文「{tokenizer.decode(prompt_ids)}」-> 下一个字符的概率")
    print("-" * 48)
    for p, i in zip(top_probs.tolist(), top_ids.tolist()):
        bar = "█" * max(1, int(p * 40))
        ch = tokenizer.itos[i].replace("\n", "\\n")
        print(f"  {ch:<4} {p * 100:6.2f}%  {bar}")
    print()


def parse_args():
    p = argparse.ArgumentParser(description="用字符级 GPT 生成文字")
    p.add_argument("--model", default="checkpoints/gpt.pt", help="模型文件路径")
    p.add_argument("--prompt", default="人工智能", help="提示词（可以是任意长度）")
    p.add_argument("--tokens", type=int, default=160, help="生成多少个字符")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--top-p", type=float, default=None, help="例如 0.95，和 top-k 可以同时用")
    p.add_argument("--num", type=int, default=1, help="生成几段")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--show-dist", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ckpt = load_model(args.model, device)

    mc = ckpt["model_config"]
    print("=" * 48)
    print("MyGPT-002 阶段二 · 字符级 GPT 文本生成")
    print("=" * 48)
    print(f"设备        : {device}")
    print(f"词表大小    : {tokenizer.vocab_size}")
    print(f"模型        : {mc['n_layer']} 层 / {mc['n_head']} 头 / {mc['n_embd']} 维")
    print(f"上下文长度  : {mc['block_size']}")
    print(f"训练步数    : {ckpt.get('step', '?')}")
    print(f"Val Loss    : {ckpt.get('val_loss', float('nan')):.4f}")
    print(f"temperature : {args.temperature}  |  top_k: {args.top_k}  |  top_p: {args.top_p}")
    print("=" * 48)

    # ---- 处理提示词 ----
    prompt_ids, skipped = tokenizer.encode_lenient(args.prompt)
    if skipped:
        print(f"[提示] 以下字符不在词表中，已跳过: {''.join(skipped)}")
    if not prompt_ids:
        prompt_ids = [torch.randint(0, tokenizer.vocab_size, (1,)).item()]
        print(f"[提示] 改用随机起始字符「{tokenizer.decode(prompt_ids)}」")

    if args.show_dist:
        # 上下文太长时只看最后 block_size 个字符
        show_distribution(model, tokenizer, prompt_ids[-mc["block_size"]:], device)

    # ---- 生成 ----
    for n in range(args.num):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        text = tokenizer.decode(out[0].tolist())

        print(f"\n[样本 {n + 1}]（⟨⟩ 里面是模型写的）")
        # 注意：提示词可能有字符被跳过，所以要按"实际编码成功的提示词"来切
        prompt_text = tokenizer.decode(prompt_ids)
        marked = prompt_text + "⟨" + text[len(prompt_text):] + "⟩"
        for line in marked.split("\n"):
            print("  " + line)

    print()


if __name__ == "__main__":
    main()
