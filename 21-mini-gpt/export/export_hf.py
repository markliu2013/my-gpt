"""把我们的 checkpoint 适配成 Hugging Face 标准格式（output/hf/）。

为什么要这一步？
    llama.cpp 官方的转换脚本 convert_hf_to_gguf.py 只认「HF 标准目录」：
    config.json + model.safetensors + tokenizer.json。
    所以这里把权重搬到一个「随机初始化的 LLaMA 壳子」里——
    只借 HuggingFace 的格式约定，不加载任何别人的权重。

搬完立刻做一次「对拍」：同一输入，HF 模型和我们手写的模型
输出的 logits 必须几乎相等，证明搬运没有错位。

从项目根目录运行：python export\\export_hf.py
"""

import json
import os
import sys

import torch

# 让脚本可以从项目根目录找到 config / model / tokenizer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from model import MiniGPT


def main():
    from transformers import LlamaConfig, LlamaForCausalLM

    # ---- 1. 读回我们自己的模型 ----
    ckpt = torch.load(config.CHECKPOINT_PATH, weights_only=False)
    cfg = ckpt["model_cfg"]
    ours = MiniGPT(**cfg)
    ours.load_state_dict(ckpt["model_state"])
    ours.eval()

    # ---- 2. 搭一个同配置的 LLaMA 壳子（随机初始化，马上被覆盖）----
    hf_cfg = LlamaConfig(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["n_embd"],
        intermediate_size=cfg["ffn_hidden"],
        num_hidden_layers=cfg["n_layer"],
        num_attention_heads=cfg["n_head"],
        num_key_value_heads=cfg["n_head"],   # 不做 GQA，K/V 头数 = Q 头数
        max_position_embeddings=cfg["block_size"],
        rms_norm_eps=cfg["rms_eps"],
        rope_theta=cfg["rope_theta"],
        tie_word_embeddings=True,            # 输出层与输入 Embedding 共享权重
        bos_token_id=1,                      # <s>
        eos_token_id=2,                      # </s>
        pad_token_id=0,                      # <unk>
    )
    hf = LlamaForCausalLM(hf_cfg)

    # ---- 3. 逐层搬运权重（名字对照表）----
    hf_state = {}
    sd = ours.state_dict()
    hf_state["model.embed_tokens.weight"] = sd["token_embedding.weight"]
    hf_state["model.norm.weight"] = sd["ln_f.weight"]
    for i in range(cfg["n_layer"]):
        p = f"blocks.{i}"
        h = f"model.layers.{i}"
        hf_state[f"{h}.input_layernorm.weight"] = sd[f"{p}.ln1.weight"]
        hf_state[f"{h}.post_attention_layernorm.weight"] = sd[f"{p}.ln2.weight"]
        hf_state[f"{h}.self_attn.q_proj.weight"] = sd[f"{p}.attn.q.weight"]
        hf_state[f"{h}.self_attn.k_proj.weight"] = sd[f"{p}.attn.k.weight"]
        hf_state[f"{h}.self_attn.v_proj.weight"] = sd[f"{p}.attn.v.weight"]
        hf_state[f"{h}.self_attn.o_proj.weight"] = sd[f"{p}.attn.o.weight"]
        hf_state[f"{h}.mlp.gate_proj.weight"] = sd[f"{p}.mlp.gate.weight"]
        hf_state[f"{h}.mlp.up_proj.weight"] = sd[f"{p}.mlp.up.weight"]
        hf_state[f"{h}.mlp.down_proj.weight"] = sd[f"{p}.mlp.down.weight"]
    hf.load_state_dict(hf_state, strict=False)   # lm_head 由权重共享自动补
    hf.tie_weights()
    hf.eval()

    # ---- 4. 对拍：两个模型对同一输入的 logits 必须一致 ----
    torch.manual_seed(0)
    idx = torch.randint(0, cfg["vocab_size"], (2, 16))
    with torch.no_grad():
        logits_ours, _ = ours(idx)
        logits_hf = hf(input_ids=idx).logits
    diff = (logits_ours - logits_hf).abs().max().item()
    print(f"对拍：手写模型 vs HF 壳子，logits 最大误差 = {diff:.2e}")
    assert diff < 1e-4, "误差过大，权重搬运或 RoPE 约定有问题"
    print("OK：误差可忽略，搬运正确")

    # ---- 5. 保存成 HF 标准目录 ----
    os.makedirs(config.HF_DIR, exist_ok=True)
    hf.save_pretrained(config.HF_DIR)

    # ---- 6. 写出字符级 tokenizer（BPE、零合并 = 逐字查表）----
    with open(config.VOCAB_PATH, encoding="utf-8") as f:
        tokens = json.load(f)["tokens"]

    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    tk = Tokenizer(BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=[], unk_token="<unk>"))
    tk.save(os.path.join(config.HF_DIR, "tokenizer.json"))

    # 特殊符号元数据：GGUF 转换器从这里读 bos/eos/unk 的 id。
    # add_bos_token=false：我们训练时文本里没有 <s>，运行时也不要自动加。
    with open(os.path.join(config.HF_DIR, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<unk>",
            "add_bos_token": False, "add_eos_token": False,
            "model_max_length": cfg["block_size"],
        }, f, ensure_ascii=False, indent=2)
    with open(os.path.join(config.HF_DIR, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump({"unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<unk>"},
                  f, ensure_ascii=False, indent=2)

    print(f"已写出 HF 目录：{config.HF_DIR}/")
    for name in sorted(os.listdir(config.HF_DIR)):
        print("  ", name)


if __name__ == "__main__":
    main()
