"""
把《西游记》整理成可以训练的一整段文本，并切出多档大小的语料。

数据来源
    ctext.org 校勘本（繁体、有标点、一段一行），由 gazhikaba/xiyouji_txt 转存。
    这里通过 jsDelivr 镜像抓取 100 回，再转成简体。
    公版文本，仅用于教学。

为什么需要预处理
    1. 网上的 txt 大多是"每行固定 30 字"的排版文件，句子被硬折行切开。
       直接训练会让模型学到"每 30 个字就换行"这个假规律。
    2. 繁体字对简体读者不友好，词表也会膨胀。
    3. 全角空格、空段落、章节标题里的多余分隔符都要清掉。

运行：
    python prepare_xiyouji.py               # 已有原始文件时直接整理
    python prepare_xiyouji.py --download    # 重新下载（需要能访问 jsDelivr）
"""

import argparse
import glob
import json
import os
import re
import urllib.parse
import urllib.request

SOURCE_DIR = "data/_source"
RAW_PATH = os.path.join(SOURCE_DIR, "xiyouji_raw.txt")
OUT_DIR = "data"

REPO = "gazhikaba/xiyouji_txt"
MIRROR = "https://fastly.jsdelivr.net/gh/"
API = "https://data.jsdelivr.com/v1/packages/gh/"

CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百零]+回")
SENTENCE_END = set("。！？…”』」》!?")


# =========================
# 1. 下载（可选）
# =========================

def download():
    """下载 100 回，拼成一个文件。只用标准库，不额外装依赖。"""
    os.makedirs(os.path.join(SOURCE_DIR, "chapters"), exist_ok=True)

    info = json.load(urllib.request.urlopen(f"{API}{REPO}@master", timeout=30))
    names = sorted(f["name"] for f in info["files"] if f["type"] == "file")
    print(f"仓库 {REPO} 共 {len(names)} 个文件，开始下载……")

    parts = []
    for name in names:
        url = MIRROR + REPO + "@master/" + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=60) as r:
            parts.append(r.read().decode("utf-8").strip())
        print("  ", name[:20], "ok")

    with open(RAW_PATH, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts))
    print(f"已保存 {RAW_PATH}（{os.path.getsize(RAW_PATH) / 1e6:.2f} MB）")


# =========================
# 2. 清洗
# =========================

def to_simplified(text: str) -> str:
    """
    繁 -> 简。

    zhconv 只在预处理阶段用一次，生成好的语料存成简体文件，
    训练代码不依赖它（少一个依赖，少一处出错的地方）。
    """
    try:
        from zhconv import convert
    except ImportError:
        print("[提示] 没装 zhconv，跳过繁简转换：pip install zhconv")
        return text

    text = convert(text, "zh-cn")

    # zhconv 是逐字/词组映射，遇到"一词多形"的古典用法会漏。
    # 这两处漏得很明显，手工补一下：
    #   著：明清白话里几乎都当"着"用（迎著 / 执著 / 站著），
    #       全书 0 处"著名""著作""显著"，所以整体替换是安全的。
    #   擡：就是"抬"的异体字，无歧义。
    # 这种"先跑通用工具，再按语料实际情况补规则"是数据清洗的常规做法。
    text = text.replace("著", "着").replace("擡", "抬")
    return text


def normalize(text: str) -> str:
    """
    整理成"一段一行"的干净文本。

    做四件事：
        1. 去掉全角空格、行首行尾空白
        2. 丢掉空行，段落之间统一用一个换行
        3. 章节标题统一成「第一回 标题」
        4. 合并被硬折行切断的半句（源文件个别段落在 HTML 转换时断过行）
    """
    lines = []
    buf = ""

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.replace("\u3000", " ").strip()
        if not line:
            continue

        # 章节标题：自己占一行，并和上文断开
        if CHAPTER_RE.match(line):
            if buf:
                lines.append(buf)
                buf = ""
            lines.append(line)
            continue

        buf += line

        # 只有落在句末标点上，才算一段结束
        tail = buf.rstrip("”』」")
        if tail and tail[-1] in SENTENCE_END:
            lines.append(buf)
            buf = ""

    if buf:
        lines.append(buf)

    # 去掉可能的 "第一回　灵根育孕…" 之间的多余空格，方便按回切分
    out = []
    for line in lines:
        if CHAPTER_RE.match(line):
            out.append("")
            out.append(re.sub(r"\s+", " ", line))
        else:
            out.append(line)
    return "\n".join(out).strip() + "\n"


def cut_at_sentence(text: str, target: int) -> str:
    """
    从开头截取约 target 个字符，但必须落在句子边界。

    为什么卡边界？
        如果正切在"行者道："中间，训练语料最后半句是残的，
        模型会学到一个没有下文的开头，评估时看起来像"模型不会接"。
    """
    if target >= len(text):
        return text
    cut = text.rfind("\n", 0, target)
    if cut < target * 0.8:                 # 没找到合适换行，退一步用句号
        cut = text.rfind("。", 0, target) + 1
    return text[:cut].rstrip() + "\n"


SIZES = {
    "1k": 1_000,
    "10k": 10_000,
    "100k": 100_000,
    "full": None,
}


# =========================
# 3. 主流程
# =========================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true", help="重新从 jsDelivr 下载原文")
    args = p.parse_args()

    if args.download or not os.path.exists(RAW_PATH):
        download()

    raw = open(RAW_PATH, encoding="utf-8").read()
    text = normalize(to_simplified(raw))

    chapters = sum(1 for line in text.split("\n") if CHAPTER_RE.match(line))

    print()
    print(f"原始         : {len(raw):>9,} 字符（繁体）")
    print(f"整理后       : {len(text):>9,} 字符（简体），{chapters} 回，词表 {len(set(text))} 个字符")
    print()

    os.makedirs(OUT_DIR, exist_ok=True)
    for tag, size in SIZES.items():
        body = text if size is None else cut_at_sentence(text, size)
        path = os.path.join(OUT_DIR, f"xiyouji_{tag}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        print(f"{path:<30} {len(body):>9,} 字符   词表 {len(set(body)):>5}")

    # 抽查：还有没有残句（不以标点结尾的行）
    bad = [
        line for line in text.split("\n")
        if line and not CHAPTER_RE.match(line)
        and line[-1] not in SENTENCE_END | set("”』」")
    ]
    print()
    print(f"疑似残句：{len(bad)} 行（正常应为 0，源文本个别标题/落款除外）")
    for line in bad[:5]:
        print("  " + line[:50])

    print()
    print("正文预览：")
    body_lines = [l for l in text.split("\n") if l and not CHAPTER_RE.match(l)]
    for line in body_lines[8:12]:
        print("  " + line[:70])


if __name__ == "__main__":
    main()
