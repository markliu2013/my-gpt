"""
MyGPT-002 阶段二：字符级 Tokenizer

这个文件只做一件事：在「文字」和「数字」之间来回翻译。

    "人工智能"  --encode-->  [0, 1, 2, 3]
    [0, 1, 2, 3] --decode-->  "人工智能"

为什么需要它？
    神经网络只会做矩阵乘法，它不认识「人」这个字，只认识 0 和 1 这样的数。
    所以第一步必须把文本变成整数，最后一步再把整数变回文本。

为什么用「字符级」？
    英文里通常用子词（BPE），中文常常按字切。
    字符级的词表最小、最直观：文本里出现过哪几个字，词表就是那几个字。
    代价是序列很长、每个 token 携带的信息很少 —— 这一点后面会看到。

重要提醒：
    词表必须在训练时建立，然后和模型参数一起保存。
    否则训练时「人=1、工=2」，生成时变成「人=2、工=1」，
    模型输出的数字就会对应到完全错误的字符。
"""

import json
import os


class CharTokenizer:
    """字符级分词器：一次处理一个字符。"""

    def __init__(self, text: str = None, chars=None):
        """
        两种构造方式：
            CharTokenizer(text="人工智能...")   # 从文本里自动收集字符（训练时用）
            CharTokenizer(chars=["人", "工"])    # 直接给定字符表（加载模型时用）
        """
        if chars is None:
            if text is None:
                raise ValueError("text 和 chars 至少要提供一个")

            # set(text)     -> 去重，得到所有出现过的字符
            # sorted(...)   -> 排序，保证每次运行分配的 ID 完全一致（可复现）
            chars = sorted(set(text))

        self.chars = list(chars)
        self.vocab_size = len(self.chars)

        # 两张互为逆运算的映射表
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}   # string to int
        self.itos = {i: ch for i, ch in enumerate(self.chars)}   # int to string

    # ---------------- 编码 / 解码 ----------------

    def encode(self, text: str) -> list:
        """
        文字 -> 数字。遇到词表里没有的字符直接报错。

        严格模式是故意的：训练阶段如果出现不认识的字符，
        说明词表和语料对不上，早点报错比后面生成出一堆乱码好。
        推理阶段想宽松一点，用下面的 encode_lenient()。
        """
        result = []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                raise ValueError(
                    f"字符 {repr(ch)} 不在词表中，请检查训练数据或词表文件"
                )
            result.append(idx)
        return result

    def encode_lenient(self, text: str):
        """
        宽松编码：跳过不认识的字符，并把它们返回给调用方提示用户。

        返回：(ids, skipped_chars)
        """
        ids, skipped = [], []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                skipped.append(ch)
            else:
                ids.append(idx)
        return ids, skipped

    def decode(self, tokens) -> str:
        """数字 -> 文字。"""
        return "".join(self.itos[int(t)] for t in tokens)

    # ---------------- 保存 / 加载 ----------------

    def to_dict(self) -> dict:
        """转成可以 json 序列化的字典，跟着 checkpoint 一起存。"""
        return {"chars": self.chars, "vocab_size": self.vocab_size}

    @classmethod
    def from_dict(cls, data: dict) -> "CharTokenizer":
        tokenizer = cls(chars=data["chars"])

        # 做个自检：存下来的词表大小必须和字符数量一致
        if tokenizer.vocab_size != data["vocab_size"]:
            raise ValueError("词表文件损坏：vocab_size 与字符数量不一致")
        return tokenizer

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    # ---------------- 杂项 ----------------

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        preview = "".join(self.chars[:20]).replace("\n", "\\n")
        more = "..." if self.vocab_size > 20 else ""
        return f"CharTokenizer(vocab_size={self.vocab_size}, chars={preview}{more})"
