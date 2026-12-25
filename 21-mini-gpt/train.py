"""训练：python train.py

流程：
    语料 → 建/存词表 → 编码 → 随机窗口 batch → AdamW 迭代 → 存 checkpoint

checkpoint 里存三样东西：
    model_state  模型权重
    model_cfg    模型超参数（导出 GGUF 时需要）
    vocab_size   词表大小（冗余但方便核对）

语料极小，loss 会很快降到接近 0——这是刻意的：
本阶段验证的是「流程能走通」，模型只要学会「问答格式 + 背书」。
"""

import os
import time

import torch

import config
from dataset import get_batch, load_ids, split_train_val
from model import MiniGPT
from tokenizer import CharTokenizer


def main():
    torch.manual_seed(config.SEED)

    # ---- 1. 语料 → 词表 → id 序列 ----
    with open(config.DATA_PATH, encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer.build_from_text(text)
    os.makedirs(os.path.dirname(config.VOCAB_PATH), exist_ok=True)
    tokenizer.save(config.VOCAB_PATH)

    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_ids, val_ids = split_train_val(ids)
    print(f"语料 {len(text)} 字 → {len(ids)} 个 token，词表 {tokenizer.vocab_size}")
    print(f"训练集 {len(train_ids)} / 验证集 {len(val_ids)}")

    # ---- 2. 模型 ----
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        block_size=config.BLOCK_SIZE,
        n_layer=config.N_LAYER,
        n_head=config.N_HEAD,
        n_embd=config.N_EMBD,
        ffn_hidden=config.FFN_HIDDEN,
        rope_theta=config.ROPE_THETA,
        rms_eps=config.RMS_EPS,
    )
    print(f"模型参数量：{model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    # ---- 3. 训练循环 ----
    @torch.no_grad()
    def eval_loss(ids_, n=20):
        model.eval()
        losses = [model(*get_batch(ids_, config.BATCH_SIZE, config.BLOCK_SIZE))[1].item() for _ in range(n)]
        model.train()
        return sum(losses) / len(losses)

    model.train()
    t0 = time.time()
    for step in range(config.STEPS):
        x, y = get_batch(train_ids, config.BATCH_SIZE, config.BLOCK_SIZE)
        _, loss = model(x, targets=y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % config.LOG_EVERY == 0 or step == config.STEPS - 1:
            print(f"step {step:5d} | train {loss.item():.4f} | val {eval_loss(val_ids):.4f}")

    print(f"训练耗时 {time.time() - t0:.1f}s")

    # ---- 4. 保存 ----
    os.makedirs(os.path.dirname(config.CHECKPOINT_PATH), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "model_cfg": model.cfg,
    }, config.CHECKPOINT_PATH)
    print(f"已保存 {config.CHECKPOINT_PATH}")

    # ---- 5. 顺手看一眼：背书背下来没有（贪心 = 每次都选概率最大的字）----
    prompt = "问：你好。\n答："
    idx = torch.tensor([tokenizer.encode(prompt)])
    out = model.generate(idx, max_new_tokens=20, temperature=0.0 + 1e-8, top_k=1)
    print(f"\n提示：{prompt!r}")
    print(f"续写：{tokenizer.decode(out[0].tolist())!r}")


if __name__ == "__main__":
    main()
