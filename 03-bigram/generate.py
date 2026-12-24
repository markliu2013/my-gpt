"""
MyGPT-001 阶段一：用训练好的模型生成文字

运行：
    python generate.py                          # 默认用 "今天" 开头
    python generate.py --prompt 机器学习
    python generate.py --temperature 0.2        # 更保守，更容易重复
    python generate.py --temperature 1.5        # 更随机，更容易胡说
    python generate.py --num 5                  # 一次生成 5 段对比
    python generate.py --show-dist              # 看模型对"下一个字符"的概率分布

观察要点：
    1. 生成的文本会"长得像"训练数据，因为模型学的是 P(下一个字符 | 当前字符)。
    2. 它常常在句子中间跑偏，因为它看不见前两个字符，更看不见整句。
    3. temperature 越低越容易陷入 "机器学习机器学习机器学习" 这种循环。
"""

import argparse
import os

import torch
import torch.nn.functional as F

from model import BigramLanguageModel


def load_model(model_path: str, device: torch.device):
    """
    从 checkpoint 恢复模型。

    注意 torch.load(weights_only=True)：
        它只允许加载"安全"的纯数据类型（tensor、dict、list、str、int）。
        我们的 checkpoint 里正好只有这些，所以不需要 pickle 的任意代码执行能力。
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"找不到模型文件 {model_path}，请先运行 python train.py"
        )

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]
    vocab_size = checkpoint["vocab_size"]
    embedding_dim = checkpoint["embedding_dim"]

    # JSON 序列化会把 int 键变成字符串，这里统一转回 int，避免 itos[0] 取不到值
    itos = {int(k): v for k, v in itos.items()}
    stoi = {str(k): int(v) for k, v in stoi.items()}

    model = BigramLanguageModel(vocab_size, embedding_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, stoi, itos, checkpoint


def encode(prompt: str, stoi: dict):
    """
    把提示词编码成 ID 列表。
    遇到词表里没有的字符（训练数据中从未出现过），跳过并提示，
    而不是直接报 KeyError —— 这在真实项目里是很常见的健壮性处理。
    """
    ids, skipped = [], []
    for ch in prompt:
        if ch in stoi:
            ids.append(stoi[ch])
        else:
            skipped.append(ch)
    if skipped:
        print(f"[提示] 以下字符不在词表中，已跳过: {''.join(skipped)}")
    return ids


def decode(ids, itos: dict) -> str:
    return "".join(itos[i] for i in ids)


def show_distribution(model, last_id: int, itos: dict, device, topn: int = 8):
    """
    把模型的输出摊开看：给定当前字符，它认为下一个字符是谁，概率多少。
    这是理解"模型到底学到了什么"最直接的方式。
    """
    with torch.no_grad():
        idx = torch.tensor([[last_id]], dtype=torch.long, device=device)
        logits = model(idx)[0, -1]             # [1,1,V] -> [V]
        probs = F.softmax(logits, dim=-1)      # [V]

    top_probs, top_ids = torch.topk(probs, min(topn, probs.numel()))
    print("-" * 46)
    print(f"当前字符: 「{itos[last_id]}」 -> 下一个字符的概率分布")
    print("-" * 46)
    for p, i in zip(top_probs.tolist(), top_ids.tolist()):
        bar = "█" * max(1, int(p * 40))
        ch = itos[i].replace("\n", "\\n")
        print(f"  {ch:<4} {p * 100:6.2f}%  {bar}")
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="用 Bigram 模型生成文字")
    parser.add_argument("--model", default="checkpoints/bigram_model.pth", help="模型路径")
    parser.add_argument("--prompt", default="今天", help="起始提示词")
    parser.add_argument("--tokens", type=int, default=80, help="生成多少个字符")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度")
    parser.add_argument("--top-k", type=int, default=None, help="只从概率最高的 k 个字符中采样")
    parser.add_argument("--num", type=int, default=1, help="生成几段")
    parser.add_argument("--seed", type=int, default=None, help="随机种子，固定后结果可复现")
    parser.add_argument("--show-dist", action="store_true", help="显示下一个字符的概率分布")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stoi, itos, checkpoint = load_model(args.model, device)

    print("=" * 46)
    print("MyGPT-001 阶段一 · 文本生成")
    print("=" * 46)
    print(f"设备        : {device}")
    print(f"词表大小    : {len(stoi)}")
    print(f"embedding   : {checkpoint['embedding_dim']} 维")
    if "final_loss" in checkpoint:
        print(f"训练 ValLoss: {checkpoint['final_loss']['val']:.4f}")
    print(f"temperature : {args.temperature}")
    print(f"top_k       : {args.top_k}")
    print("=" * 46)

    # ---- 处理提示词 ----
    if args.prompt:
        prompt_ids = encode(args.prompt, stoi)
    else:
        prompt_ids = []

    if len(prompt_ids) == 0:
        # 提示词为空或全是生僻字：随机挑一个字符作为起点
        prompt_ids = [torch.randint(0, len(stoi), (1,)).item()]
        print(f"[提示] 改用随机起始字符: 「{itos[prompt_ids[0]]}」")

    if args.show_dist:
        show_distribution(model, prompt_ids[-1], itos, device)

    # ---- 生成 ----
    for n in range(args.num):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        text = decode(out[0].tolist(), itos)

        print(f"\n[样本 {n + 1}]")
        # 训练语料里带换行，所以生成结果里也会出现换行——原样按行打印，看得更清楚
        n_prompt = len(prompt_ids)
        lines = text.split("\n")
        consumed = 0
        for line in lines:
            head = line[: max(0, n_prompt - consumed)]
            tail = line[max(0, n_prompt - consumed):]
            consumed += len(line) + 1
            if head and tail:
                print(f"  {head}⟨{tail}⟩")
            elif head:
                print(f"  {head}")
            else:
                print(f"  ⟨{tail}⟩" if tail else "")


if __name__ == "__main__":
    main()
