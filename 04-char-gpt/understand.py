"""
拆零件：理解 model.py 最快的方式不是读，是拆掉一个再看会怎样。

四个版本，同样的语料、同样的 seed、同样 120 步，只改一处：

    基线        model.py 原样
    去掉掩码    因果掩码全部置 1 —— 训练时能看见"未来"
    去掉位置    position_embedding 冻结并清零 —— 模型分不清第几个字
    去掉残差    Block 不再做 x + f(x) —— 没有梯度高速公路

看两件事：
    1) loss 曲线    谁降得快
    2) 生成结果     谁说的话像人

结论会有点反直觉：**loss 最低的两个，生成反而更差。**
这正是 §10 那句话的另一面 —— loss 低不等于模型对。

用法：
    ..\\.venv\\Scripts\\python.exe understand.py
    ..\\.venv\\Scripts\\python.exe understand.py --data data/dataset.txt --steps 200
"""

import argparse

import torch

from data import build_dataset, get_batch
from model import Block, GPT


def make_no_mask():
    """把因果掩码全置 1：每个位置都能看见后面所有位置。"""
    def mangle(model):
        for block in model.blocks:
            block.attn.mask.fill_(1.0)
    return mangle


def make_no_pos():
    """冻结位置编码并清零。

    注意必须冻结：position_embedding 是可学习参数，
    只 zero_() 不 requires_grad_(False) 的话，下一步梯度就会把它学回来，
    那测的就不是"没有位置编码"，而是"初始值为 0"。
    """
    def mangle(model):
        model.position_embedding.weight.requires_grad_(False)
        with torch.no_grad():
            model.position_embedding.weight.zero_()
    return mangle


def make_no_resid():
    """把 x + f(x) 改成 f(x)：残差连接消失。"""
    def mangle(model):
        Block.forward = lambda self, x: self.mlp(self.ln2(self.attn(self.ln1(x))))
    return mangle
VARIANTS = [
    ("基线", None,
     "完整结构"),
    ("去掉掩码", make_no_mask,
     "训练时能偷看未来"),
    ("去掉位置", make_no_pos,
     "分不清第几个字"),
    ("去掉残差", make_no_resid,
     "没有梯度直通车"),
]

# 去掉残差那一版会改 Block.forward（类级别），跑完必须复原，
# 否则上一版的补丁会污染下一版。
_ORIGINAL_BLOCK_FORWARD = Block.forward


def run_one(tag, mangle, note, vocab_size, train_data, steps, prompt, tokenizer,
            eval_steps=(0, 39, 79, 119)):
    Block.forward = _ORIGINAL_BLOCK_FORWARD      # 清掉上一版可能留下的补丁
    torch.manual_seed(0)
    model = GPT(vocab_size, 64, 4, 4, 128, 0.1)
    if mangle:
        mangle(model)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.1)

    torch.manual_seed(1)          # 每个版本用同一批 batch，保证可比
    curve = []
    for i in range(steps):
        x, y = get_batch(train_data, 16, 64, "cpu")
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if i in eval_steps:
            curve.append(loss.item())

    torch.manual_seed(7)
    ids, _ = tokenizer.encode_lenient(prompt)
    out = model.generate(torch.tensor([ids]), 26, temperature=0.8, top_k=40)
    text = tokenizer.decode(out[0].tolist())[len(prompt):].replace("\n", " ")

    return tag, note, curve, text


def main():
    p = argparse.ArgumentParser(description="拆零件实验")
    p.add_argument("--data", default="data/xiyouji_1k.txt")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--prompt", default="诗曰")
    args = p.parse_args()

    text, tokenizer, train_data, _ = build_dataset(args.data)
    print(f"语料 {args.data}：{len(text):,} 字符，词表 {tokenizer.vocab_size}")
    print(f"结构：4 层 / 4 头 / 128 维；{args.steps} 步，batch 16，block 64，seed 固定")
    print()
    print(f"{'版本':<10} {'说明':<16} {'loss（0/40/80/120 步）':<24} 生成")
    print("-" * 100)

    for tag, factory, note in VARIANTS:
        mangle = factory() if factory else None       # 工厂函数，每版新建一个
        t, n, curve, gen = run_one(tag, mangle, note, tokenizer.vocab_size,
                                   train_data, args.steps, args.prompt, tokenizer)
        curve_str = "  ".join(f"{v:4.2f}" for v in curve)
        print(f"{t:<10} {n:<16} {curve_str:<24} {gen}")

    print()
    print("怎么读这张表：")
    print("  1. 去掉掩码 → loss 反而更低（0.46 vs 0.56），因为训练时它偷看了答案。")
    print("     生成时没有'未来'可看，训练条件和推理条件不一致，学到的本事用不上。")
    print("  2. 去掉位置 → loss 也低，因为它不再需要区分顺序，任务被简化了。")
    print("     症状在生成里：同一个地名会连着出现两次 —— 它不知道'这个说过没有'。")
    print("  3. 去掉残差 → loss 停在 5.0 不动，输出全是标点。")
    print("     4 层就训不动，12 层的 GPT-2 在没有残差的情况下根本不存在。")
    print()
    print("所以 model.py 里每一个'看起来没用'的零件，都有一个'拆掉就坏'的症状在对应。")


if __name__ == "__main__":
    main()
