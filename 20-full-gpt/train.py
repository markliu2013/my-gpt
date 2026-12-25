"""Train a tiny GPT from random initialization on data/conversations.txt."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from config import GPTConfig, TrainConfig
from dataset import LMDataset
from model import MiniGPT
from tokenizer import ByteTokenizer, EOS_ID

PROMPTS = ["今天天气", "人工", "我叫", "你喜欢", "你好"]


def parse_args() -> argparse.Namespace:
    d = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=d.data_path)
    p.add_argument("--out", default=d.ckpt_dir)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--steps", type=int, default=d.max_steps)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--eval-interval", type=int, default=d.eval_interval)
    p.add_argument("--seed", type=int, default=d.seed)
    return p.parse_args()


@torch.no_grad()
def sample(model: MiniGPT, tokenizer: ByteTokenizer, prompt: str) -> str:
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=64, temperature=0.8, top_k=40, eos_id=EOS_ID)
    return tokenizer.decode(out[0].tolist())


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    tokenizer = ByteTokenizer()
    config = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = MiniGPT(config)

    print(f"model params: {model.num_params():,}")
    print(f"arch: {config.to_dict()}")

    dataset = LMDataset(args.data, tokenizer, config.block_size)
    print(f"corpus tokens: {len(dataset.data)}  windows: {len(dataset)}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    gen = torch.Generator().manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[tuple[int, float]] = []

    model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = dataset.get_batch(args.batch_size, gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            print(f"step {step:5d} | loss {loss.item():.4f}", flush=True)
            history.append((step, loss.item()))

    elapsed = time.time() - t0
    final_loss = history[-1][1]
    print(f"done in {elapsed:.1f}s, final loss {final_loss:.4f}")

    ckpt_path = out_dir / "tiny-gpt.pt"
    torch.save(
        {
            "config": config.to_dict(),
            "model": model.state_dict(),
            "step": args.steps,
            "loss": final_loss,
        },
        ckpt_path,
    )
    tokenizer.save_pretrained(out_dir)

    with (out_dir / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss"])
        w.writerows(history)

    samples = []
    print("\n--- samples ---")
    for prompt in PROMPTS:
        text = sample(model, tokenizer, prompt)
        print(f"[{prompt}] -> {text!r}")
        samples.append(f"[{prompt}] -> {text}")
    (out_dir / "samples.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
    print(f"\nsaved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
