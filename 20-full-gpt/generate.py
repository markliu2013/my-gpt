"""Generate text from a saved checkpoint."""

from __future__ import annotations

import argparse

import torch

from config import GPTConfig
from model import MiniGPT
from tokenizer import ByteTokenizer, EOS_ID


def load_model(ckpt_path: str) -> tuple[MiniGPT, ByteTokenizer]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = GPTConfig(**ckpt["config"])
    model = MiniGPT(config)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ByteTokenizer()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint/tiny-gpt.pt")
    p.add_argument("--prompt", default="今天天气")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.ckpt)
    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=EOS_ID,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
