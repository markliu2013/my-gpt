"""
MyGPT-002 阶段二：四组对照实验

回答三个问题：
    数据变多，模型是不是真的更好？
    模型变大，效果是不是一定更好？
    Loss 更低，生成效果是不是一定更好？

每个实验只改一个变量，其余完全固定（同样的 seed、同样的步数）。

运行：
    python experiments.py                 # 默认每组 1200 步，CPU 大约 4~6 分钟
    python experiments.py --steps 600     # 更快，但结论会弱一些

产物：
    checkpoints/experiments/exp_A.pt ...
    checkpoints/experiments/experiments.md   汇总表，可直接贴进学习笔记
"""

import argparse
import csv
import os

from train import train


# 四组配置：每次只改一个变量
EXPERIMENTS = [
    {
        "name": "A",
        "title": "小语料 · 标准模型",
        "desc": "1 KB 教学语料 + 4 层 128 维",
        "cfg": {
            "data_path": "data/dataset.txt",
            "n_layer": 4, "n_head": 4, "n_embd": 128,
            "dropout": 0.1, "batch_size": 24, "block_size": 64,
        },
    },
    {
        "name": "B",
        "title": "大语料 · 标准模型",
        "desc": "2 KB 长语料 + 4 层 128 维（唯一变化：数据）",
        "cfg": {
            "data_path": "data/dataset_long.txt",
            "n_layer": 4, "n_head": 4, "n_embd": 128,
            "dropout": 0.1, "batch_size": 24, "block_size": 64,
        },
    },
    {
        "name": "C",
        "title": "大语料 · 小模型",
        "desc": "2 KB 长语料 + 2 层 64 维（唯一变化：容量）",
        "cfg": {
            "data_path": "data/dataset_long.txt",
            "n_layer": 2, "n_head": 2, "n_embd": 64,
            "dropout": 0.1, "batch_size": 24, "block_size": 64,
        },
    },
    {
        "name": "D",
        "title": "大语料 · 训练不足",
        "desc": "2 KB 长语料 + 4 层 128 维，只训练 150 步（唯一变化：步数）",
        "steps": 150,
        "cfg": {
            "data_path": "data/dataset_long.txt",
            "n_layer": 4, "n_head": 4, "n_embd": 128,
            "dropout": 0.1, "batch_size": 24, "block_size": 64,
        },
    },
]


def main():
    parser = argparse.ArgumentParser(description="跑四组对照实验")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = os.path.join("checkpoints", "experiments")
    os.makedirs(out_root, exist_ok=True)

    results = []
    for exp in EXPERIMENTS:
        print("=" * 62)
        print(f"实验 {exp['name']}：{exp['title']}  —— {exp['desc']}")
        print("=" * 62)

        res = train(
            {
                **exp["cfg"],
                "max_iters": exp.get("steps", args.steps),
                "eval_interval": args.eval_interval,
                "seed": args.seed,
                "out_dir": os.path.join(out_root, f"exp_{exp['name']}"),
            },
            verbose=False,
            sample_prompt="人工智能",
        )

        results.append({
            "name": exp["name"],
            "title": exp["title"],
            "desc": exp["desc"],
            "data": exp["cfg"]["data_path"].split("/")[-1],
            "params": res["params"],
            "steps": exp.get("steps", args.steps),
            "train": res["train"],
            "val": res["val"],
            "best_val": res["best_val"],
            "seconds": res["seconds"],
            "sample": res["sample"],
        })

        print(f"  Train Loss {res['train']:.4f} | Val Loss {res['val']:.4f} "
              f"| 参数量 {res['params']:,} | {res['seconds']:.0f} 秒")
        print()

    # ---------- 汇总成 markdown ----------
    lines = [
        "# 字符级 GPT 对照实验",
        "",
        f"固定条件：seed={args.seed}，batch_size=24，block_size=64，默认训练 {args.steps} 步（实验 D 除外）。",
        "",
        "| 实验 | 配置 | 参数量 | 训练步数 | Train Loss | Val Loss | 耗时 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['title']} | {r['params']:,} | {r['steps']} | "
            f"{r['train']:.4f} | {r['val']:.4f} | {r['seconds']:.0f}s |"
        )

    lines += ["", "## 生成样例（temperature=0.8, top_k=20）", ""]
    for r in results:
        lines.append(f"### 实验 {r['name']} · {r['title']}")
        lines.append("")
        for line in r["sample"].split("\n"):
            if line.strip():
                lines.append(f"> {line}")
        lines.append("")

    md_path = os.path.join(out_root, "experiments.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    with open(os.path.join(out_root, "experiments.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "data", "params", "steps", "train", "val", "best_val", "seconds"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print("=" * 62)
    print(f"汇总已写入 {md_path}")
    print("=" * 62)


if __name__ == "__main__":
    main()
