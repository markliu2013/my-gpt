"""Build release/: the exact folder layout that is uploaded to Hugging Face Hub.

Target repo: https://huggingface.co/markliu2013/moneynote-gpt

release/
├── README.md                  model card (copied from MODEL_CARD.md)
├── config.json                HF GPT2Config
├── tokenizer.json             fast byte-level GPT-2 tokenizer
├── tokenizer_config.json
├── model.safetensors          original fp32 weights, loadable by GPT2LMHeadModel
└── gguf/
    ├── moneynote-gpt-f16.gguf
    └── moneynote-gpt-q4_k_m.gguf

The Q4_K_M file is produced by Ollama (0.32+): it imports the F16 GGUF into a
temporary model with `--quantize q4_K_M`, then we copy the resulting model blob
out of Ollama's store and delete the temporary model. No llama.cpp build needed.

Usage:
    ../.venv/Scripts/python build_release.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file

from config import MODEL_NAME, GPTConfig
from export_gguf import load_checkpoint, write_gguf
from tokenizer import EOS_ID, EOS_TOKEN, ByteTokenizer

# In this project these are nn.Linear weights shaped [out, in]; HF GPT-2 stores
# them as Conv1D weights shaped [in, out], so they must be transposed.
_TRANSPOSE_SUFFIXES = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


def write_safetensors(state_dict: dict[str, torch.Tensor], dest: Path) -> None:
    """Convert project state_dict to HF GPT2LMHeadModel naming/layout."""
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if name == "lm_head.weight":
            # Tied to wte.weight; transformers re-ties it on load, and
            # safetensors refuses to store two names sharing one storage.
            continue
        if name.endswith(_TRANSPOSE_SUFFIXES):
            tensor = tensor.t().contiguous()
        out["transformer." + name] = tensor.detach().cpu().clone().contiguous()
    save_file(out, str(dest), metadata={"format": "pt"})
    print(f"wrote {dest} ({dest.stat().st_size / 1024:.1f} KiB)")


def write_config(config: GPTConfig, dest: Path) -> None:
    cfg = {
        "model_type": "gpt2",
        "architectures": ["GPT2LMHeadModel"],
        "vocab_size": config.vocab_size,
        "n_positions": config.block_size,
        "n_ctx": config.block_size,
        "n_embd": config.n_embd,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_inner": 4 * config.n_embd,
        "activation_function": "gelu_new",
        "layer_norm_epsilon": 1e-5,
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": config.dropout,
        "bos_token_id": EOS_ID,
        "eos_token_id": EOS_ID,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
    }
    dest.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dest}")


def write_tokenizer(config: GPTConfig, dest: Path) -> None:
    """Write tokenizer.json + tokenizer_config.json loadable via AutoTokenizer."""
    from transformers import GPT2Tokenizer  # local import: slow import

    tok = ByteTokenizer()
    vocab = {token: i for i, token in enumerate(tok.id_to_token)}
    hf_tok = GPT2Tokenizer(
        vocab=vocab,
        merges=[],
        bos_token=EOS_TOKEN,
        eos_token=EOS_TOKEN,
        unk_token=EOS_TOKEN,
        pad_token=EOS_TOKEN,
    )
    hf_tok.save_pretrained(str(dest))

    cfg_path = dest / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update(
        {
            "tokenizer_class": "GPT2TokenizerFast",
            "model_max_length": config.block_size,
            "add_prefix_space": False,
            "add_bos_token": False,
            "add_eos_token": False,
        }
    )
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dest / 'tokenizer.json'} ({(dest / 'tokenizer.json').stat().st_size} B)")
    print(f"wrote {cfg_path}")


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _ollama_models_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or (Path.home() / ".ollama" / "models"))


def quantize_q4_k_m(f16_path: Path, dest: Path, model_name: str) -> None:
    """Quantize the F16 GGUF to Q4_K_M through Ollama's built-in quantizer."""
    tmp_name = f"{model_name}-q4build-{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="moneynote_quant_") as td:
        tmp = Path(td)
        shutil.copyfile(f16_path, tmp / "input.gguf")
        (tmp / "Modelfile").write_text('FROM ./input.gguf\n', encoding="utf-8")

        res = _run(["ollama", "create", tmp_name, "-f", str(tmp / "Modelfile"), "--quantize", "q4_K_M"], cwd=tmp)
        if res.returncode != 0:
            raise RuntimeError(
                "ollama quantize failed (need Ollama running and supporting "
                "`ollama create --quantize`):\n" + (res.stderr or res.stdout).strip()
            )
        try:
            manifest = (
                _ollama_models_dir() / "manifests" / "registry.ollama.ai" / "library" / tmp_name / "latest"
            )
            if not manifest.exists():
                raise RuntimeError(f"ollama manifest not found: {manifest}")
            layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
            layer = next(l for l in layers if l["mediaType"] == "application/vnd.ollama.image.model")
            blob = _ollama_models_dir() / "blobs" / layer["digest"].replace(":", "-")
            if not blob.exists():
                raise RuntimeError(f"ollama model blob not found: {blob}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(blob, dest)
        finally:
            rm = _run(["ollama", "rm", tmp_name])
            if rm.returncode != 0:
                print(f"warning: failed to remove temporary ollama model {tmp_name}", flush=True)
    print(f"wrote {dest} ({dest.stat().st_size / 1024:.1f} KiB)")


def verify_release(out_dir: Path, config: GPTConfig, model, tokenizer: ByteTokenizer) -> None:
    """Load the release through transformers and make sure it matches the original model."""
    from transformers import AutoTokenizer, GPT2LMHeadModel

    hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
    for text in ["今天天气", "hello", "我叫小明。"]:
        assert hf_tok.encode(text, add_special_tokens=False) == tokenizer.encode(text), text
        assert hf_tok.decode(hf_tok.encode(text, add_special_tokens=False)) == text, text
    print("verify: tokenizer encode/decode matches ByteTokenizer")

    hf_model = GPT2LMHeadModel.from_pretrained(str(out_dir))
    hf_model.eval()
    ids = torch.tensor([tokenizer.encode("今天天气")], dtype=torch.long)
    with torch.no_grad():
        ours, _ = model(ids)
        theirs = hf_model(ids).logits
    diff = (ours - theirs).abs().max().item()
    assert diff < 1e-3, f"logits mismatch: {diff}"
    print(f"verify: GPT2LMHeadModel logits match (max abs diff {diff:.2e}), params {sum(p.numel() for p in hf_model.parameters()):,}")

    import gguf

    for path in sorted((out_dir / "gguf").glob("*.gguf")):
        reader = gguf.GGUFReader(str(path), "r")
        counts = Counter(t.tensor_type.name for t in reader.tensors)
        name = reader.get_field("general.name")
        arch = reader.get_field("general.architecture")
        print(
            f"verify: {path.name} arch={arch.contents() if arch else '?'} "
            f"name={name.contents() if name else '?'} types={dict(sorted(counts.items()))}"
        )


def build_release(ckpt_path: str | Path, out_dir: str | Path, model_name: str = MODEL_NAME) -> None:
    ckpt_path = Path(ckpt_path)
    out = Path(out_dir)
    (out / "gguf").mkdir(parents=True, exist_ok=True)

    config, model, ckpt = load_checkpoint(ckpt_path)
    tokenizer = ByteTokenizer()

    write_safetensors(ckpt["model"], out / "model.safetensors")
    write_config(config, out / "config.json")
    write_tokenizer(config, out)

    f16 = out / "gguf" / f"{model_name}-f16.gguf"
    write_gguf(ckpt_path, f16, model_name)

    q4 = out / "gguf" / f"{model_name}-q4_k_m.gguf"
    quantize_q4_k_m(f16, q4, model_name)

    card = Path("MODEL_CARD.md")
    if not card.exists():
        raise SystemExit("MODEL_CARD.md not found; run from the project root")
    shutil.copyfile(card, out / "README.md")
    print(f"wrote {out / 'README.md'}")

    verify_release(out, config, model, tokenizer)
    print(f"\nrelease ready: {out.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint/tiny-gpt.pt")
    p.add_argument("--out-dir", default="release")
    p.add_argument("--name", default=MODEL_NAME)
    args = p.parse_args()
    build_release(args.ckpt, args.out_dir, args.name)


if __name__ == "__main__":
    main()
