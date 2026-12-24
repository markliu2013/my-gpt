"""
MyGPT-001 阶段一：训练字符级 Bigram 语言模型

整个脚本按数据流动的顺序执行，从上往下读就是一条完整流水线：

    读文本 -> 建词表 -> 编码成数字 -> 切 train/val
           -> 建模型 -> 循环(取batch -> 前向 -> 算loss -> 反向 -> 更新)
           -> 评估 -> 保存 checkpoint

运行：
    python train.py                     # 用默认配置训练 2000 步
    python train.py --epochs 500        # 改训练步数
    python train.py --embedding-dim 64  # 改向量维度
    python train.py --data data/train.txt --save checkpoints/mymodel.pth
"""

import argparse
import csv
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import BigramLanguageModel


# =========================
# 1. 默认配置
# =========================

DEFAULT_CONFIG = {
    "data_path": "data/train.txt",
    "save_path": "checkpoints/bigram_model.pth",
    "log_path": "checkpoints/loss_history.csv",
    "embedding_dim": 16,     # 每个字符被表示成多少维向量
    "batch_size": 64,        # 每次同时训练多少个样本
    "epochs": 2000,          # 参数更新次数（每步只用 1 个 batch）
    "learning_rate": 0.01,   # Adam 的学习率
    "val_ratio": 0.1,        # 验证集比例
    "eval_interval": 100,    # 每多少步评估一次
    "eval_batches": 32,      # 评估时取多少个 batch 求平均
    "seed": 42,
}


# =========================
# 2. 工具函数
# =========================

def set_seed(seed: int):
    """
    固定随机种子。
    影响三处随机性：数据切分、batch 采样、参数初始化。
    固定之后，同一个配置跑两次，loss 曲线几乎完全一样，方便对比实验。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """有 CUDA 就用 GPU，没有就用 CPU。本阶段数据量很小，CPU 完全够用。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_vocab(text: str):
    """
    构建字符级词汇表。

    sorted(set(text)) 做三件事：
        set(text)     -> 去重，得到所有出现过的字符
        sorted(...)   -> 排序，保证每次运行得到的 ID 完全一致（可复现！）
        enumerate     -> 分配 0, 1, 2, ...

    两个映射互为逆运算：
        stoi: string to int    "今" -> 0
        itos: int to string      0 -> "今"
    """
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos


def prepare_data(cfg: dict):
    """
    读文本 -> 建词表 -> 编码 -> 切分。

    返回的 data 是一个一维 LongTensor，比如：
        tensor([10, 20, 20, 30, 40, ...])
    它就是把整篇文本"翻译"成了数字序列。
    """
    with open(cfg["data_path"], "r", encoding="utf-8") as f:
        text = f.read()

    if len(text) < 2:
        raise ValueError("训练文本太短了，至少需要 2 个字符。")

    stoi, itos = build_vocab(text)
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    # 按时间顺序切分：前面 90% 训练，最后 10% 验证。
    # 语言模型不能用随机切分，否则验证集和训练集会有大量重叠的上下文。
    n_train = int(len(data) * (1 - cfg["val_ratio"]))
    n_train = max(1, min(n_train, len(data) - 1))
    train_data = data[:n_train]
    val_data = data[n_train:]

    return text, data, train_data, val_data, stoi, itos


def get_batch(data: torch.Tensor, batch_size: int, device: torch.device, generator=None):
    """
    随机采样一个 batch 的 (输入, 目标) 对。

    核心只有两行：
        x = data[i]        当前字符
        y = data[i + 1]    下一个字符   <- 这就是"标签"

    举例，data = [今, 天, 天, 气, 很, 好]（编号 10,20,20,30,40,50）：
        取 i=0 -> x=今, y=天
        取 i=1 -> x=天, y=天
        取 i=2 -> x=天, y=气
    所以同一个「天」，有时标签是「天」，有时是「气」——
    Bigram 无法区分，因为它看不到更前面的上下文。这正是它的局限。
    """
    if len(data) < 2:
        raise ValueError("数据太短，无法构造 (x, y) 样本对。")

    # high = len(data) - 1，保证 i + 1 不越界
    ix = torch.randint(0, len(data) - 1, (batch_size,), generator=generator)
    x = data[ix].to(device)          # [B]
    y = data[ix + 1].to(device)      # [B]
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device) -> dict:
    """
    在固定的若干 batch 上评估 loss。

    为什么要单独评估？
        训练时每个 batch 的 loss 抖动很大（只有 64 个样本）。
        评估时取多个 batch 求平均，才能看清趋势。
    为什么要 model.eval()？
        本模型没有 Dropout / BatchNorm，所以其实没区别，
        但养成习惯：评估前切 eval，评估后切回 train。

    注意这里的 eval_generator 每次评估都重新播种：
        如果一直复用同一个 generator，它抽到的 batch 会随评估次数变化，
        同样的模型就会测出 0.78 和 0.82 这种不同的数字，实验之间没法比较。
        固定种子 = 每次都在同一批样本上打分，结果才可复现、可对比。
    """
    model.eval()
    eval_generator = torch.Generator(device="cpu").manual_seed(1234)

    result = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg["eval_batches"])
        for i in range(cfg["eval_batches"]):
            xb, yb = get_batch(data, cfg["batch_size"], device, eval_generator)
            logits = model(xb)                    # [B, V]
            loss = F.cross_entropy(logits, yb)    # 标量
            losses[i] = loss.item()
        result[name] = losses.mean().item()
    model.train()
    return result


def print_loss_curve(history: list):
    """
    用方块字符画一个极简 loss 曲线（不依赖 matplotlib）。
    ▁ 表示最低点，█ 表示最高点。
    """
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


# =========================
# 3. 训练主体
# =========================

def train_model(cfg: dict, verbose: bool = True) -> dict:
    """
    完整训练流程。返回一个结果字典，给 experiments.py 汇总用。
    """
    cfg = {**DEFAULT_CONFIG, **cfg}   # 用默认值补齐缺失字段

    set_seed(cfg["seed"])
    device = get_device()

    # ---------- 数据 ----------
    text, data, train_data, val_data, stoi, itos = prepare_data(cfg)
    vocab_size = len(stoi)

    if verbose:
        print("=" * 60)
        print("MyGPT-001 阶段一 · 字符级 Bigram 语言模型")
        print("=" * 60)
        print(f"使用设备        : {device}")
        print(f"训练文本长度    : {len(text)} 个字符")
        print(f"字符数量(词表)  : {vocab_size}")
        print(f"训练样本数量    : {len(train_data)}")
        print(f"验证样本数量    : {len(val_data)}")
        print(f"理论初始 loss   : {torch.log(torch.tensor(float(vocab_size))).item():.4f}  (= ln(词表大小))")
        print()

    # ---------- 模型 ----------
    model = BigramLanguageModel(vocab_size, cfg["embedding_dim"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    # 交叉熵：把 logits 变成概率分布，然后看"正确答案"那一格的概率有多高
    # loss = -ln(正确字符的概率)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print(f"模型参数量      : {model.num_parameters()} 个")
        print(f"embedding_dim   : {cfg['embedding_dim']}")
        print(f"batch_size      : {cfg['batch_size']}")
        print(f"训练步数        : {cfg['epochs']}")
        print(f"学习率          : {cfg['learning_rate']}")
        print("-" * 60)

    # ---------- 循环训练 ----------
    history = []
    start_time = time.time()

    for step in range(1, cfg["epochs"] + 1):
        # 1) 取一个 batch
        xb, yb = get_batch(train_data, cfg["batch_size"], device)

        # 2) 前向：字符 ID -> logits（未归一化分数）
        logits = model(xb)                    # [B, V]

        # 3) 算损失：预测分布 vs 正确答案
        loss = criterion(logits, yb)

        # 4) 清空上一步的梯度（PyTorch 默认会累加，必须手动清零）
        optimizer.zero_grad(set_to_none=True)

        # 5) 反向传播：自动算出每个参数的梯度
        loss.backward()

        # 6) 用梯度更新参数：θ = θ - lr * grad（Adam 会自适应调整步长）
        optimizer.step()

        # 7) 定期评估
        if step == 1 or step % cfg["eval_interval"] == 0 or step == cfg["epochs"]:
            ev = estimate_loss(model, train_data, val_data, cfg, device)
            history.append({"step": step, "train": ev["train"], "val": ev["val"]})

            if verbose:
                print(
                    f"Step {step:>5}/{cfg['epochs']} | "
                    f"Train Loss: {ev['train']:.4f} | "
                    f"Val Loss: {ev['val']:.4f}"
                )

    elapsed = time.time() - start_time

    # ---------- 训练结束：看看模型学到了什么 ----------
    final = history[-1]
    sample = ""

    if verbose:
        print("-" * 60)
        print(f"训练完成，耗时 {elapsed:.1f} 秒")
        print(f"最终 Train Loss: {final['train']:.4f} | Val Loss: {final['val']:.4f}")
        print(f"困惑度(perplexity) = exp(val_loss) = {torch.exp(torch.tensor(final['val'])).item():.2f}")
        print()
        print("loss 曲线（左低右高）：")
        print_loss_curve(history)
        print()

        # 用训练好的模型生成一段文字，直观看看效果
        start_ch = "今" if "今" in stoi else itos[0]
        idx = torch.tensor([[stoi[start_ch]]], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=60, temperature=0.8)
        sample = "".join(itos[i] for i in out[0].tolist())
        print("训练后生成样例（temperature=0.8）：")
        print("  " + sample.replace("\n", " "))
        print()

    # ---------- 保存 ----------
    save_path = cfg["save_path"]
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # 注意：checkpoint 里不只要存参数，还要存词表！
    # 否则 generate.py 拿到参数也不知道 "id=5" 对应哪个字符。
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "stoi": stoi,
            "itos": itos,
            "vocab_size": vocab_size,
            "embedding_dim": cfg["embedding_dim"],
            "config": cfg,
            "history": history,
            "final_loss": final,
        },
        save_path,
    )

    if verbose:
        print(f"模型已保存: {save_path}")
        print("下一步运行: python generate.py --prompt 今天")

    # ---------- 保存 loss 历史 ----------
    log_path = cfg["log_path"]
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train", "val"])
        writer.writeheader()
        writer.writerows(history)

    return {
        "config": cfg,
        "vocab_size": vocab_size,
        "num_params": model.num_parameters(),
        "history": history,
        "final_train": final["train"],
        "final_val": final["val"],
        "sample": sample,
        "seconds": elapsed,
        "save_path": save_path,
        "checkpoint": {
            "model_state_dict": model.state_dict(),
            "stoi": stoi,
            "itos": itos,
            "vocab_size": vocab_size,
            "embedding_dim": cfg["embedding_dim"],
        },
    }


# =========================
# 4. 命令行入口
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="训练字符级 Bigram 语言模型")
    parser.add_argument("--data", default=DEFAULT_CONFIG["data_path"], help="训练文本路径")
    parser.add_argument("--save", default=DEFAULT_CONFIG["save_path"], help="模型保存路径")
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_CONFIG["embedding_dim"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["learning_rate"])
    parser.add_argument("--eval-interval", type=int, default=DEFAULT_CONFIG["eval_interval"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = {
        "data_path": args.data,
        "save_path": args.save,
        "log_path": os.path.join(os.path.dirname(args.save) or ".", "loss_history.csv"),
        "embedding_dim": args.embedding_dim,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "eval_interval": args.eval_interval,
        "seed": args.seed,
    }
    train_model(cfg, verbose=True)


if __name__ == "__main__":
    main()
