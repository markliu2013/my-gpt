from dataclasses import asdict, dataclass

# Public model / Hugging Face repo name used by the release files and GGUF metadata.
MODEL_NAME = "moneynote-gpt"


@dataclass
class GPTConfig:
    vocab_size: int = 257          # 256 byte tokens + 1 eos
    block_size: int = 64           # context length
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig:
    data_path: str = "data/conversations.txt"
    ckpt_dir: str = "checkpoint"
    batch_size: int = 16
    max_steps: int = 600
    lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 50
    seed: int = 42
    device: str = "cpu"
