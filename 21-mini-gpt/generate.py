"""加载 checkpoint 生成文本，验证训练产物。

用法：
    python generate.py                          # 默认提示词
    python generate.py --prompt "问：再见。\n答：" --max-new 20 --temperature 0.8 --top-k 10
"""

import argparse

import torch

import config
from model import MiniGPT
from tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="问：你好。\n答：")
    parser.add_argument("--max-new", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    ckpt = torch.load(config.CHECKPOINT_PATH, weights_only=False)
    model = MiniGPT(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state"])

    tokenizer = CharTokenizer.load(config.VOCAB_PATH)

    prompt = args.prompt.replace("\\n", "\n")   # 命令行里用 \n 表示换行
    idx = torch.tensor([tokenizer.encode(prompt)])
    out = model.generate(idx, max_new_tokens=args.max_new,
                         temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)

    print("=== 提示 ===")
    print(prompt)
    print("=== 续写 ===")
    print(tokenizer.decode(out[0, idx.shape[1]:].tolist()))


if __name__ == "__main__":
    main()
