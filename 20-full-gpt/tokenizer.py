"""Character-level (byte-level) tokenizer, no BPE.

Each token is one UTF-8 byte, mapped the same way as GPT-2's byte encoder so
the exported GGUF can be tokenized correctly by llama.cpp / Ollama.
Vocabulary: 256 byte tokens + 1 EOS token ("<|endoftext|>").
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

EOS_TOKEN = "<|endoftext|>"
EOS_ID = 256


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class ByteTokenizer:
    vocab_size = EOS_ID + 1

    def __init__(self) -> None:
        self.byte_to_char = bytes_to_unicode()
        self.char_to_byte = {v: k for k, v in self.byte_to_char.items()}
        # token id -> token string
        self.id_to_token = [self.byte_to_char[b] for b in range(256)] + [EOS_TOKEN]

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = [b for b in text.encode("utf-8")]
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for i in ids:
            if i == EOS_ID:
                continue
            raw.append(self.char_to_byte[self.id_to_token[i]])
        return raw.decode("utf-8", errors="replace")

    def save_pretrained(self, out_dir: str | Path) -> None:
        """Write vocab files both for this project and for HF/llama.cpp tooling."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        vocab = {tok: i for i, tok in enumerate(self.id_to_token)}
        (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        (out / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        (out / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "GPT2TokenizerFast",
                    "bos_token": EOS_TOKEN,
                    "eos_token": EOS_TOKEN,
                    "pad_token": EOS_TOKEN,
                    "unk_token": EOS_TOKEN,
                    "add_bos_token": False,
                    "add_eos_token": False,
                    "model_max_length": 64,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (out / "special_tokens_map.json").write_text(
            json.dumps(
                {
                    "bos_token": EOS_TOKEN,
                    "eos_token": EOS_TOKEN,
                    "pad_token": EOS_TOKEN,
                    "unk_token": EOS_TOKEN,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


@lru_cache(maxsize=1)
def get_tokenizer() -> ByteTokenizer:
    return ByteTokenizer()
