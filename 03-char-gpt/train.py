"""
MyGPT-002 阶段二：训练字符级 GPT

训练循环只有 6 步，和阶段一的 Bigram 一模一样：

    取一个 batch
      -> 前向：算出每个位置对每个字符的分数
      -> 算 loss：正确答案那一格的概率有多低
      -> 清梯度
      -> 反向传播：算出每个参数的梯度
      -> 优化器更新参数

变的只是中间的模型：从「两层」变成了「N 层 Transformer」。

运行：
    python train.py                                  # 默认配置，CPU 上几分钟
    python train.py --max-iters 1000                 # 少训练一会儿
    python train.py --data data/dataset_long.txt     # 换更长的语料
    python train.py --n-layer 2 --n-embd 64          # 换更小的模型
"""

import argparse
import csv
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim

from data import build_dataset, get_batch
from model import GPT


# =========================
# 1. 默认配置
# =========================

DEFAULT_CONFIG = {
    "data_path": "data/dataset.txt",
    "out_dir": "checkpoints",
    "val_ratio": 0.1,

    # ---- 训练 ----
    "batch_size": 24,        # 一次同时训练多少条序列
    "block_size": 64,        # 每条序列多长 = 模型能看多远
    "max_iters": 2000,       # 参数更新次数
    "learning_rate": 3e-3,   # 小模型 + 小数据，学习率可以比大模型大一些
    "min_lr_ratio": 0.1,     # 余弦退火最终降到 lr * 0.1
    "warmup_iters": 100,     # 前 100 步线性升温，避免一开始就把参数带偏
    "weight_decay": 0.1,     # 只作用在矩阵参数上，Embedding / LayerNorm 不加
    "grad_clip": 1.0,        # 梯度裁剪，防止偶发的梯度爆炸

    # ---- 模型 ----
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "dropout": 0.1,

    # ---- 评估 ----
    "eval_interval": 100,
    "eval_batches": 20,
    "eval_seed": 1234,

    "seed": 42,
    "device": "auto",
}


# =========================
# 2. 工具函数
# =========================

def set_seed(seed: int):
    """
    固定三处随机性：python 的 random、torch 的初始化、数据采样。
    固定之后同配置跑两次，loss 曲线几乎完全重合，实验才可比。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr(step: int, cfg: dict) -> float:
    r"""
    学习率计划：先 warmup，再余弦退火。

    warmup：模型刚初始化时梯度方向很乱，用很小的学习率试探；
            100 步之后升到最大值。
    余弦：  训练后期逐渐变小，让模型在最优点附近细调，而不是一直大步跳。

    画出来是这样：
        lr
         │    ___________
         │   /           \___
         │  /                \___
         └─/────────────────────── step
          warmup      cosine
    """
    lr = cfg["learning_rate"]
    if step < cfg["warmup_iters"]:
        return lr * (step + 1) / cfg["warmup_iters"]

    progress = (step - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
    progress = min(1.0, progress)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = lr * cfg["min_lr_ratio"]
    return min_lr + coeff * (lr - min_lr)


def build_optimizer(model: GPT, cfg: dict) -> optim.Optimizer:
    """
    参数分两组：
        矩阵参数（Linear / Embedding 的 weight） -> 加 weight_decay，抑制过拟合
        其他参数（LayerNorm 的 weight/bias、各种 bias） -> 不加

    为什么 Embedding 也不加？
        对词向量做权重衰减，会把出现次数少的字符向量往 0 拽，
        小数据集上很容易把小词表"压扁"。这是常见做法，不是硬性规则。
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embedding = "embedding" in name
        if p.dim() >= 2 and not is_embedding:
            decay.append(p)
        else:
            no_decay.append(p)

    return optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg["learning_rate"],
        betas=(0.9, 0.95),
    )


@torch.no_grad()
def estimate_loss(model: GPT, train_data, val_data, cfg: dict, device, block_size: int = None) -> dict:
    """
    在固定的一批样本上评估 loss。

    为什么要固定 eval_seed？
        训练时每个 batch 都是随机抽的，loss 抖动很大。
        评估时用同一批样本打分，不同 step 的数字才能直接比较。

    为什么 block_size 允许动态缩小？
        验证集只有整篇文本的 10%。如果语料本身很短（比如 500 字），
        验证集可能不足 block_size，直接按 64 切就会越界报错。
        这里退化成"有多少用多少"，保证小数据也能跑起来。
        注意：上下文变短，loss 的绝对值会略微偏高，实验之间要留意。
    """
    model.eval()
    block_size = block_size or cfg["block_size"]
    generator = torch.Generator(device="cpu").manual_seed(cfg["eval_seed"])

    result = {}
    for name, data in (("train", train_data), ("val", val_data)):
        # 至少要留 2 个字符，才能切出 (x, y)
        cur_block = min(block_size, len(data) - 2)
        if cur_block <= 0:
            raise ValueError(f"{name} 数据太短（{len(data)} 个字符），无法评估")

        losses = torch.zeros(cfg["eval_batches"])
        for i in range(cfg["eval_batches"]):
            x, y = get_batch(data, cfg["batch_size"], cur_block, device, generator)
            _, loss = model(x, y)
            losses[i] = loss.item()

        result[name] = losses.mean().item()

    model.train()
    return result


def print_loss_curve(history: list):
    """用方块字符画一条极简 loss 曲线，不依赖 matplotlib。"""
    if len(history) < 2:
        return
    blocks = "▁▂▃▄▅▆▇█"
    for key in ("train", "val"):
        values = [h[key] for h in history]
        lo, hi = min(values), max(values)
        span = max(hi - lo, 1e-9)
        line = "".join(
            blocks[min(len(blocks) - 1, int((v - lo) / span * (len(blocks) - 1)))]
            for v in values
        )
        print(f"  {key:<5} {lo:.4f} {line} {hi:.4f}")


@torch.no_grad()
def sample_text(model: GPT, tokenizer, prompt: str, device, max_new_tokens: int = 120) -> str:
    """训练完立刻用模型写一段，直观看看它学到了什么。"""
    ids, skipped = tokenizer.encode_lenient(prompt) if prompt else ([], [])
    if skipped:
        print(f"[提示] 提示词里这些字符不在词表中，已跳过: {''.join(skipped)}")
    if not ids:
        ids = [tokenizer.stoi[tokenizer.chars[0]]]

    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20)
    return tokenizer.decode(out[0].tolist())


# =========================
# 3. 训练主体
# =========================

def train(cfg: dict, verbose: bool = True, sample_prompt: str = "人工智能") -> dict:
    cfg = {**DEFAULT_CONFIG, **cfg}

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    # ---------- 数据 ----------
    text, tokenizer, train_data, val_data = build_dataset(cfg["data_path"], cfg["val_ratio"])
    vocab_size = tokenizer.vocab_size

    if len(train_data) <= cfg["block_size"] + 1:
        # 语料太短时自动把上下文缩到能放下的大小，避免直接崩掉
        cfg["block_size"] = max(8, len(train_data) // 2)
        if verbose:
            print(f"[提示] 语料较短，block_size 自动调整为 {cfg['block_size']}")

    # ---------- 模型 ----------
    model = GPT(
        vocab_size=vocab_size,
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = build_optimizer(model, cfg)

    if verbose:
        print("=" * 62)
        print("MyGPT-002 阶段二 · 字符级 GPT")
        print("=" * 62)
        print(f"使用设备        : {device}")
        print(f"训练文本        : {cfg['data_path']}（{len(text)} 个字符）")
        print(f"词表大小        : {vocab_size}")
        print(f"训练 / 验证字符 : {len(train_data)} / {len(val_data)}")
        print(f"初始 loss 参考  : ln(词表大小) = {math.log(vocab_size):.4f}")
        print("-" * 62)
        print(f"模型结构        : n_layer={cfg['n_layer']}, n_head={cfg['n_head']}, n_embd={cfg['n_embd']}")
        print(f"上下文长度      : {cfg['block_size']}")
        print(f"batch_size      : {cfg['batch_size']}  （每步 {cfg['batch_size'] * cfg['block_size']} 个字符）")
        print(f"参数量          : {model.num_parameters(non_embedding=False):,}")
        print(f"训练步数        : {cfg['max_iters']}")
        print("-" * 62)

    # ---------- 训练循环 ----------
    history = []
    best_val = float("inf")
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "gpt.pt")

    start = time.time()
    model.train()

    for step in range(1, cfg["max_iters"] + 1):
        # 1) 学习率
        lr = get_lr(step - 1, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # 2) 取 batch
        x, y = get_batch(train_data, cfg["batch_size"], cfg["block_size"], device)

        # 3) 前向 + 损失
        _, loss = model(x, y)

        # 4) 清梯度 -> 反向 -> 裁剪 -> 更新
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"] > 0:
            # 所有梯度合起来的长度超过 1.0 就等比例缩小，防止一步走飞
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        # 5) 定期评估 + 保存最优
        if step == 1 or step % cfg["eval_interval"] == 0 or step == cfg["max_iters"]:
            ev = estimate_loss(model, train_data, val_data, cfg, device)
            history.append({"step": step, "train": ev["train"], "val": ev["val"], "lr": lr})

            if verbose:
                print(
                    f"Step {step:>5}/{cfg['max_iters']} | lr {lr:.2e} | "
                    f"Train Loss {ev['train']:.4f} | Val Loss {ev['val']:.4f}"
                )

            # 验证 loss 创新低就存一份 best，方便后面挑模型
            if ev["val"] < best_val:
                best_val = ev["val"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": {
                            "vocab_size": vocab_size,
                            "block_size": cfg["block_size"],
                            "n_layer": cfg["n_layer"],
                            "n_head": cfg["n_head"],
                            "n_embd": cfg["n_embd"],
                            "dropout": cfg["dropout"],
                        },
                        "tokenizer": tokenizer.to_dict(),
                        "step": step,
                        "val_loss": ev["val"],
                    },
                    os.path.join(out_dir, "gpt_best.pt"),
                )

    elapsed = time.time() - start

    # ---------- 收尾：保存 + 生成样例 ----------
    final = history[-1]

    # checkpoint 里必须同时存 参数 + 模型结构 + 词表，
    # 少任何一样，generate.py 都无法单独把模型还原出来。
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "vocab_size": vocab_size,
                "block_size": cfg["block_size"],
                "n_layer": cfg["n_layer"],
                "n_head": cfg["n_head"],
                "n_embd": cfg["n_embd"],
                "dropout": cfg["dropout"],
            },
            "tokenizer": tokenizer.to_dict(),
            "step": cfg["max_iters"],
            "val_loss": final["val"],
            "history": history,
            "train_config": cfg,
        },
        ckpt_path,
    )

    with open(os.path.join(out_dir, "loss_history.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train", "val", "lr"])
        writer.writeheader()
        writer.writerows(history)

    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({**cfg, "vocab_size": vocab_size, "num_params": model.num_parameters(False)}, f,
                  ensure_ascii=False, indent=2)

    sample = ""
    if cfg["max_iters"] > 0:
        sample = sample_text(model, tokenizer, sample_prompt, device)

    if verbose:
        print("-" * 62)
        print(f"训练完成，耗时 {elapsed:.1f} 秒（{elapsed / max(1, cfg['max_iters']) * 1000:.0f} ms/step）")
        print(f"最终 Train Loss {final['train']:.4f} | Val Loss {final['val']:.4f} | Best Val {best_val:.4f}")
        print(f"困惑度 perplexity = exp(val_loss) = {math.exp(final['val']):.2f}")
        print()
        print("loss 曲线（从低到高：▁▂▃▄▅▆▇█）")
        print_loss_curve(history)
        print()

        # Val Loss 高于 ln(词表大小) 是正常的，但看起来很反直觉，解释一下
        if final["val"] > math.log(vocab_size):
            print("[怎么读这个 Val Loss]")
            print(f"  ln(词表大小) = {math.log(vocab_size):.2f} 是「完全瞎猜」的水平。")
            print("  Val Loss 比它还高，说明验证集里有些字符组合模型几乎没见过，")
            print("  而模型训练得太自信，给这些组合的概率接近 0 -> -log(0) 就会很大。")
            print("  这不是代码错误，是过拟合 + 语料太小的直接结果。")
            print("  想看更健康的曲线：换 data/dataset_long.txt，或减少 --max-iters。")
            print()
        print(f"生成样例（提示词「{sample_prompt}」，temperature=0.8, top_k=20）：")
        for line in sample.split("\n"):
            if line.strip():
                print("  " + line)
        print()
        print(f"模型已保存: {ckpt_path}（best: {os.path.join(out_dir, 'gpt_best.pt')}）")
        print("下一步: python generate.py --prompt 人工智能")

    return {
        "train": final["train"],
        "val": final["val"],
        "best_val": best_val,
        "params": model.num_parameters(False),
        "seconds": elapsed,
        "history": history,
        "sample": sample,
        "vocab_size": vocab_size,
        "config": cfg,
    }


# =========================
# 4. 命令行入口
# =========================

def parse_args():
    p = argparse.ArgumentParser(description="训练字符级 GPT")
    p.add_argument("--data", default=DEFAULT_CONFIG["data_path"])
    p.add_argument("--out-dir", default=DEFAULT_CONFIG["out_dir"])
    p.add_argument("--max-iters", type=int, default=DEFAULT_CONFIG["max_iters"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--block-size", type=int, default=DEFAULT_CONFIG["block_size"])
    p.add_argument("--n-layer", type=int, default=DEFAULT_CONFIG["n_layer"])
    p.add_argument("--n-head", type=int, default=DEFAULT_CONFIG["n_head"])
    p.add_argument("--n-embd", type=int, default=DEFAULT_CONFIG["n_embd"])
    p.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["learning_rate"])
    p.add_argument("--eval-interval", type=int, default=DEFAULT_CONFIG["eval_interval"])
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    p.add_argument("--device", default=DEFAULT_CONFIG["device"],
                   help="auto / cpu / cuda / mps")
    p.add_argument("--sample-prompt", default="人工智能", help="训练结束后用来试写一段的提示词")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = {
        "data_path": args.data,
        "out_dir": args.out_dir,
        "max_iters": args.max_iters,
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_embd": args.n_embd,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "eval_interval": args.eval_interval,
        "seed": args.seed,
        "device": args.device,
    }
    train(cfg, verbose=not args.quiet, sample_prompt=args.sample_prompt)


if __name__ == "__main__":
    main()
