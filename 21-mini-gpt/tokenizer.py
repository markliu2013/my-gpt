"""字符级 Tokenizer：一个字（或标点）就是一个 Token。

第一版不用 BPE，原因：
    1. 语料只有一千多字，字符级词表才一百多个，模型可以做到极小；
    2. 训练与推理的「分词规则」必须完全一致，字符级规则最简单、不会出错；
    3. BPE 是后续阶段的独立课题。

词表顺序（id 从 0 开始）：
    0  <unk>   未见过的字
    1  <s>     句首标记（本流程只作为 GGUF 元数据存在，训练文本里不出现）
    2  </s>    句尾标记（同上）
    3+ 语料中出现的字符（排序去重，保证每次生成词表一致）

这个文件既是训练用的 tokenizer，也是导出 tokenizer.json 的唯一事实来源：
    导出 GGUF 时，export/export_hf.py 会读取 data/vocab.json，
    保证「训练时的 id」和「Ollama 里的 id」是同一套。
"""

import json


SPECIAL_TOKENS = ["<unk>", "<s>", "</s>"]


class CharTokenizer:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.stoi = {t: i for i, t in enumerate(tokens)}
        self.unk_id = self.stoi["<unk>"]

    # ---------------- 构建 / 保存 / 加载 ----------------

    @classmethod
    def build_from_text(cls, text: str) -> "CharTokenizer":
        """从语料里收集所有出现过的字符，排序去重，拼在特殊符号后面。"""
        chars = sorted(set(text))
        return cls(SPECIAL_TOKENS + chars)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tokens": self.tokens}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["tokens"])

    # ---------------- 编码 / 解码 ----------------

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        """逐字查表；没见过的字给 <unk>。"""
        return [self.stoi.get(c, self.unk_id) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids)


if __name__ == "__main__":
    # 自检：用词表里的字编码再解码，应当完全一致
    tok = CharTokenizer.build_from_text("你好，世界！")

    ids = tok.encode("你好，世界！")
    print("tokens :", tok.tokens)
    print("encode :", ids)
    print("decode :", tok.decode(ids))
    assert tok.decode(ids) == "你好，世界！"

    # 没见过的字 -> <unk>
    ids = tok.encode("你A好")
    print("含未知字:", ids, "->", tok.decode(ids))
    assert ids[1] == tok.unk_id
    print("OK：字符级 tokenizer 自检通过")
