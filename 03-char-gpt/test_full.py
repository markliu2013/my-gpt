"""
一台命令测完《西游记》全本模型（72 万字训练出来的那个）。

它把三件事按顺序做一遍，结论直接打印出来：

    测试 1  同一个提示词，不同 temperature —— 看"随机性"只在哪些地方起作用
    测试 2  语料里不存在的提示词 —— 统计 8 字片段命中率，判断是背书还是造句
    测试 3  下一个字符的概率分布 —— 不用猜，直接看模型认为该接什么

用法：

    ..\\.venv\\Scripts\\python.exe test_full.py
    ..\\.venv\\Scripts\\python.exe test_full.py --prompt 悟空 --tokens 120
    ..\\.venv\\Scripts\\python.exe test_full.py --model checkpoints/scale/100k/gpt.pt \\
                                              --corpus data/xiyouji_100k.txt

注意：模型和语料必须配对。全本模型的词表是 4413 个字，
拿 100KB 模型（词表 347）去配全本语料，或者反过来，算出来的命中率是无意义的。
"""

import argparse
import os

import torch

from generate import show_distribution
from probe import coverage, load

ROOT = os.path.dirname(os.path.abspath(__file__))

# 这四组提示词里，前两个在《西游记》原文中出现过，后两个是没有的。
# 对比它们的命中率，比只看一个提示词有说服力。
DEFAULT_PROMPTS = ["行者道", "三藏道", "深度学习正在", "语言模型可以处理"]

# 命中率高到这个程度，基本可以判定"在复读原文"
MEMORIZE_THRESHOLD = 0.6


def bar(ratio: float, width: int = 30) -> str:
    """把 0~1 的比例画成一条横条。"""
    filled = int(round(ratio * width))
    return "█" * filled + "─" * (width - filled)


def section(title: str):
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)
    print()


def main():
    p = argparse.ArgumentParser(description="《西游记》全本模型测试台")
    p.add_argument("--model", default="checkpoints/scale/full/gpt.pt")
    p.add_argument("--corpus", default="data/xiyouji_full.txt")
    p.add_argument("--prompt", default="行者道", help="测试 1 用它")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS),
                   help="测试 2 的提示词，逗号分隔")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- 0. 加载 ----------
    if not os.path.exists(args.model):
        raise SystemExit(
            f"找不到模型 {args.model}\n"
            f"先训练：..\\.venv\\Scripts\\python.exe corpus_scale.py --tiers full"
        )
    model, tokenizer, ckpt = load(args.model, device)

    corpus = open(args.corpus, encoding="utf-8").read()
    chars = len(corpus)
    # 只数可学习参数。state_dict 里还包含每个 Block 的因果掩码 buffer
    # （4 层 × 64×64 = 16,384 个常数），算进去会让参数量虚高。
    params = sum(p.numel() for p in model.parameters())

    print()
    print(f"《西游记》语料模型 · 测试台")
    print("-" * 68)
    print(f"模型文件    : {args.model}")
    print(f"语料文件    : {args.corpus}（{chars:,} 字符）")
    print(f"结构 / 参数 : {model.n_layer} 层 {model.n_head} 头 {model.n_embd} 维 / "
          f"{params:,} 个数值")
    print(f"词表 / 步数 : {tokenizer.vocab_size:,} 个字 / 第 {ckpt.get('step')} 步")
    print(f"Val Loss    : {ckpt.get('val_loss'):.4f}    "
          f"（困惑度 ≈ {torch.tensor(ckpt.get('val_loss')).exp():.1f}）")
    print(f"参数 / 字符 : {params / chars:.2f} : 1")
    print(f"设备        : {device}")

    # ---------- 测试 1：temperature ----------
    section("测试 1  同一个提示词，三个 temperature")

    ids, skipped = tokenizer.encode_lenient(args.prompt)
    if skipped:
        print(f"[注意] 提示词里有词表外的字，已跳过：{skipped}")
    if not ids:
        raise SystemExit("提示词编码后是空的，换一个")

    for temp in (0.4, 0.8, 1.2):
        torch.manual_seed(args.seed)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, args.tokens, temperature=temp, top_k=40)
        text = tokenizer.decode(out[0].tolist())
        head = tokenizer.decode(ids)
        body = text[len(head):].replace("\n", " ⏎ ")

        hit, total = coverage(body, corpus)
        print(f"T = {temp}    （片段命中 {hit}/{total} = {hit / max(1, total):.0%}）")
        print(f"  {head}⟨{body}⟩")
        print()

    print("怎么看：温度确实会改变命中率，但方向和很多人想的不一样 ——")
    print("       T 越低越保守，越倾向于接「背得最熟的那句」，所以命中率反而更高；")
    print("       T 越高越敢换路，命中率下降，但从来说不出书里没有的「事实」。")
    print("       温度调的是「选哪条已知路径」，不是「知不知道新东西」。")

    # ---------- 测试 2：泛化 ----------
    section("测试 2  语料里没有的提示词，它还能不能接下去")

    rows = []
    for prompt in [s.strip() for s in args.prompts.split(",") if s.strip()]:
        ids, skipped = tokenizer.encode_lenient(prompt)
        if not ids:
            print(f"[跳过] 提示词「{prompt}」整个都不在词表里")
            continue

        torch.manual_seed(args.seed)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, 48, temperature=0.8, top_k=40)
        body = tokenizer.decode(out[0].tolist())[len(prompt):]

        hit, total = coverage(body, corpus)
        ratio = hit / max(1, total)
        in_corpus = prompt in corpus
        seam = (prompt + body[:6]).replace("\n", "")
        seam_new = seam not in corpus

        rows.append((prompt, in_corpus, ratio, seam_new))
        print(f"提示词「{prompt}」"
              f"{'（原文里有）' if in_corpus else '（原文里没有）'}")
        print(f"  续写: {body.replace(chr(10), ' ⏎ ')[:70]}")
        print(f"  8 字片段命中语料: {hit}/{total} = {ratio:.0%}")
        print(f"  接缝「{seam[:14]}」在原文中: {'不存在 ← 新造的' if seam_new else '存在'}")
        print()

    # ---------- 测试 3：概率分布 ----------
    section("测试 3  下一个字符，它到底在想什么")

    for prompt in ("行者", "却说那"):
        ids, skipped = tokenizer.encode_lenient(prompt)
        if ids:
            show_distribution(model, tokenizer, ids, device, topn=6)

    # ---------- 结论 ----------
    section("结论")

    if rows:
        avg = sum(r[2] for r in rows) / len(rows)
        print(f"四组提示词的平均 8 字命中率：{avg:.0%}  [{bar(avg)}]")
        print()
        if avg >= MEMORIZE_THRESHOLD:
            print("判定：仍在背原文。每条话都能在书里找到 —— 参数相对语料还是太多了。")
        elif avg >= 0.2:
            print("判定：半背半造。格式和用词是学来的，句子有一部分是新的。")
        else:
            print("判定：已经在造句。它说的内容书里没有，只是腔调还像《西游记》。")
        print()
        print("参考（同结构、2000 步）：1 KB ≈100%，10 KB ≈90%，100 KB ≈15%，全本 ≈10%。")
        print("      这条曲线就是 README §10 里那张表，现在你自己跑出来了。")

    print()
    print("想看得更细：")
    print(f"  generate.py --model {args.model} --prompt 悟空 --show-dist")
    print(f"  corpus_scale.py --tiers full --skip-train     # 只重算指标，不重训")
    print()


if __name__ == "__main__":
    main()
