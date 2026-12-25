"""Load conversations.txt into a token stream and sample next-token batches."""

from __future__ import annotations

from pathlib import Path

import torch

from tokenizer import ByteTokenizer


def load_token_stream(path: str | Path, tokenizer: ByteTokenizer) -> list[int]:
    """Each non-empty line is one document ending with EOS."""
    ids: list[int] = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        ids.extend(tokenizer.encode(line, add_eos=True))
    return ids


class LMDataset:
    """Randomly crops (block_size + 1) windows from the token stream."""

    def __init__(self, path: str | Path, tokenizer: ByteTokenizer, block_size: int) -> None:
        self.data = torch.tensor(load_token_stream(path, tokenizer), dtype=torch.long)
        self.block_size = block_size
        if len(self.data) <= block_size:
            raise ValueError(
                f"corpus too small: {len(self.data)} tokens, need > {block_size}"
            )

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def get_batch(self, batch_size: int, generator: torch.Generator, device: str = "cpu"):
        max_start = len(self.data) - self.block_size - 1
        starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
        x = torch.stack([self.data[i : i + self.block_size] for i in starts.tolist()])
        y = torch.stack([self.data[i + 1 : i + 1 + self.block_size] for i in starts.tolist()])
        return x.to(device), y.to(device)
