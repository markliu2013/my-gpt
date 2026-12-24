"""
MyGPT-001 阶段一 · 实验脚本：把 5 个对比实验一次跑完

文档里建议的 5 个实验，用同一份代码、只改一个变量就能完成：

    A  小数据 · embedding 16 · 100  步
    B  小数据 · embedding 16 · 500  步
    C  小数据 · embedding 16 · 2000 步
    D  小数据 · embedding 64 · 2000 步   <- 只改模型容量
    E  大数据 · embedding 16 · 2000 步   <- 只改数据量

运行：
    python experiments.py              # 全部跑一遍
    python experiments.py --only C D   # 只跑指定实验

关于实验 E：
    Bigram 能学到的东西，只取决于"哪些字符相邻"。
    把同一份语料重复十遍，相邻关系完全不变，所以 loss 不会明显下降。
    这本身就是一条重要结论：
        数据量增加，只有在带来"新模式"时才有价值。
    等你有了真实的大语料（比如第二阶段的 TinyStories），用
        python experiments.py --big-data data/tinystories.txt
    就能跑出更有意义的对照。
"""

import argparse
import csv
import os
import random

from train import DEFAULT_CONFIG, train_model


def build_10x_corpus(src_path: str, dst_path: str, repeat: int = 10, seed: int = 0):
    """
    造一份 10 倍大小的语料：把原文本按句/行打散后重复拼接。
    只改变数据量，不引入新的字符组合。
    """
    with open(src_path, "r", encoding="utf-8") as f:
        blocks = [line for line in f.read().split("\n") if line.strip()]

    rng = random.Random(seed)
    out_lines = []
    for _ in range(repeat):
        shuffled = blocks[:]
        rng.shuffle(shuffled)
        out_lines.extend(shuffled)

    os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    return dst_path


def main():
    parser = argparse.ArgumentParser(description="跑阶段一的对比实验")
    parser.add_argument("--only", nargs="*", default=None, help="只跑指定实验名，如 C D")
    parser.add_argument("--eval-interval", type=int, default=None, help="评估间隔（默认按步数自适应）")
    parser.add_argument("--big-data", default=None, help="实验 E 使用的大语料路径")
    args = parser.parse_args()

    base = "data/train.txt"

    if args.big_data:
        big_data = args.big_data
    else:
        big_data = build_10x_corpus(base, "data/train_10x.txt")
        print(f"[准备] 已生成 10 倍语料: {big_data}\n")

    experiments = [
        {"name": "A", "desc": "小数据 16维 100步",  "cfg": {"epochs": 100,  "embedding_dim": 16, "data_path": base}},
        {"name": "B", "desc": "小数据 16维 500步",  "cfg": {"epochs": 500,  "embedding_dim": 16, "data_path": base}},
        {"name": "C", "desc": "小数据 16维 2000步", "cfg": {"epochs": 2000, "embedding_dim": 16, "data_path": base}},
        {"name": "D", "desc": "小数据 64维 2000步", "cfg": {"epochs": 2000, "embedding_dim": 64, "data_path": base}},
        {"name": "E", "desc": "大数据 16维 2000步", "cfg": {"epochs": 2000, "embedding_dim": 16, "data_path": big_data}},
    ]

    if args.only:
        wanted = {n.upper() for n in args.only}
        experiments = [e for e in experiments if e["name"] in wanted]
        if not experiments:
            print(f"没有匹配的实验: {args.only}")
            return

    results = []
    for exp in experiments:
        steps = exp["cfg"]["epochs"]
        # 小步数实验也要能看到中间过程
        interval = args.eval_interval or max(10, steps // 10)
        cfg = {
            **DEFAULT_CONFIG,
            **exp["cfg"],
            "save_path": f"checkpoints/exp_{exp['name']}.pth",
            "log_path": f"checkpoints/exp_{exp['name']}_loss.csv",
            "eval_interval": interval,
        }
        print("\n" + "#" * 60)
        print(f"# 实验 {exp['name']}：{exp['desc']}")
        print("#" * 60)

        r = train_model(cfg, verbose=True)
        results.append({**exp, **r})
        print()

    # ---------- 汇总表格 ----------
    print("\n" + "=" * 88)
    print("实验汇总")
    print("=" * 88)
    header = f"{'实验':<4} {'配置':<20} {'参数量':>8} {'TrainLoss':>10} {'ValLoss':>9} {'耗时(s)':>8}"
    print(header)
    print("-" * 88)
    for r in results:
        print(
            f"{r['name']:<4} {r['desc']:<20} {r['num_params']:>8} "
            f"{r['final_train']:>10.4f} {r['final_val']:>9.4f} {r['seconds']:>8.1f}"
        )
    print("=" * 88)

    print("\n生成效果对比（同一个起点「今」，temperature=0.8）：")
    for r in results:
        sample = r["sample"].replace("\n", " ")[:60]
        print(f"  {r['name']}: {sample}")

    if not args.big_data:
        print(
            "\n⚠ 关于实验 E 的解读：\n"
            "   它是把同一份语料重复十遍得到的，因此验证集里的句子在训练集里已经原样出现过，\n"
            "   所以 E 的 Val Loss 会异常低（0.7x）。这不是模型变强了，而是数据泄漏（data leakage）。\n"
            "   这条「假指标」恰好解释了为什么大模型的数据管线里「去重」是不可跳过的一步：\n"
            "   只要验证集和训练集有重叠，你看到的 loss 就是假的。\n"
            "   Train Loss 才是在同一分布下的可信对比：A→B 明显下降，B→C→D→E 基本持平。"
        )

    # 写一份 markdown，方便贴到笔记里
    md_path = "checkpoints/experiments.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| 实验 | 配置 | 参数量 | Train Loss | Val Loss | 生成效果 |\n")
        f.write("|---|---|---:|---:|---:|---|\n")
        for r in results:
            sample = r["sample"].replace("|", "／").replace("\n", " ")[:40]
            f.write(
                f"| {r['name']} | {r['desc']} | {r['num_params']} | "
                f"{r['final_train']:.4f} | {r['final_val']:.4f} | {sample} |\n"
            )

    with open("checkpoints/experiments.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["实验", "配置", "参数量", "train_loss", "val_loss", "耗时", "样例"])
        for r in results:
            writer.writerow([
                r["name"], r["desc"], r["num_params"],
                f"{r['final_train']:.4f}", f"{r['final_val']:.4f}",
                f"{r['seconds']:.1f}", r["sample"].replace("\n", " "),
            ])

    print(f"\n结果已保存: {md_path}")


if __name__ == "__main__":
    main()
