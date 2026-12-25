"""Export checkpoint/tiny-gpt.pt to a GGUF file (arch = gpt2) for Ollama.

The model is GPT-2 architecture by construction, so we write the GGUF directly
using gguf-py with llama.cpp's GPT-2 tensor naming and metadata. No llama.cpp
build or Hugging Face conversion script is needed.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np
import torch

from config import GPTConfig
from model import MiniGPT
from tokenizer import EOS_ID, ByteTokenizer


def _add(writer: gguf.GGUFWriter, name: str, tensor: torch.Tensor, dtype) -> None:
    # 1-D tensors (LayerNorm weights, biases) stay fp32: llama.cpp does not
    # support fp16 operands for those ops.
    if tensor.ndim == 1:
        dtype = np.float32
    arr = tensor.detach().cpu().to(torch.float32).numpy().astype(dtype)
    writer.add_tensor(name, np.ascontiguousarray(arr))


def export_gguf(ckpt_path: str, out_path: str, out_dir: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = GPTConfig(**ckpt["config"])
    model = MiniGPT(config)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = ByteTokenizer()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(out), arch="gpt2")
    writer.add_name("tiny-gpt")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.n_embd)
    writer.add_block_count(config.n_layer)
    writer.add_feed_forward_length(4 * config.n_embd)
    writer.add_head_count(config.n_head)
    writer.add_layer_norm_eps(1e-5)

    # Tokenizer: byte-level vocab (GPT-2 style, no merges)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokenizer.id_to_token)
    writer.add_token_types(
        [gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.CONTROL]
    )
    # gguf-py skips empty arrays, but llama.cpp requires the merges key to exist.
    # A dummy pair of non-vocab tokens is harmless: no merge can ever match.
    writer.add_token_merges(["\u0100 \u0100"])
    writer.add_bos_token_id(EOS_ID)
    writer.add_eos_token_id(EOS_ID)
    writer.add_pad_token_id(EOS_ID)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    dtype = np.float16
    sd = model.state_dict()
    _add(writer, "token_embd.weight", sd["wte.weight"], dtype)
    _add(writer, "position_embd.weight", sd["wpe.weight"], dtype)
    _add(writer, "output_norm.weight", sd["ln_f.weight"], dtype)
    _add(writer, "output_norm.bias", sd["ln_f.bias"], dtype)

    for i in range(config.n_layer):
        p = f"h.{i}."
        gg = f"blk.{i}."
        _add(writer, gg + "attn_norm.weight", sd[p + "ln_1.weight"], dtype)
        _add(writer, gg + "attn_norm.bias", sd[p + "ln_1.bias"], dtype)
        _add(writer, gg + "attn_qkv.weight", sd[p + "attn.c_attn.weight"], dtype)
        _add(writer, gg + "attn_qkv.bias", sd[p + "attn.c_attn.bias"], dtype)
        _add(writer, gg + "attn_output.weight", sd[p + "attn.c_proj.weight"], dtype)
        _add(writer, gg + "attn_output.bias", sd[p + "attn.c_proj.bias"], dtype)
        _add(writer, gg + "ffn_norm.weight", sd[p + "ln_2.weight"], dtype)
        _add(writer, gg + "ffn_norm.bias", sd[p + "ln_2.bias"], dtype)
        _add(writer, gg + "ffn_up.weight", sd[p + "mlp.c_fc.weight"], dtype)
        _add(writer, gg + "ffn_up.bias", sd[p + "mlp.c_fc.bias"], dtype)
        _add(writer, gg + "ffn_down.weight", sd[p + "mlp.c_proj.weight"], dtype)
        _add(writer, gg + "ffn_down.bias", sd[p + "mlp.c_proj.bias"], dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")

    # Bundle config + tokenizer + model card next to the GGUF for HF upload
    pack = Path(out_dir)
    pack.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(pack)
    (pack / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt2",
                "architectures": ["GPT2LMHeadModel"],
                "vocab_size": config.vocab_size,
                "n_ctx": config.block_size,
                "n_positions": config.block_size,
                "n_embd": config.n_embd,
                "n_layer": config.n_layer,
                "n_head": config.n_head,
                "n_inner": 4 * config.n_embd,
                "layer_norm_epsilon": 1e-5,
                "activation_function": "gelu_new",
                "bos_token_id": EOS_ID,
                "eos_token_id": EOS_ID,
                "tie_word_embeddings": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    card = Path("MODEL_CARD.md")
    if card.exists():
        shutil.copyfile(card, pack / "README.md")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint/tiny-gpt.pt")
    p.add_argument("--out", default="export/tiny-gpt.gguf")
    p.add_argument("--out-dir", default="export")
    args = p.parse_args()
    export_gguf(args.ckpt, args.out, args.out_dir)


if __name__ == "__main__":
    main()
