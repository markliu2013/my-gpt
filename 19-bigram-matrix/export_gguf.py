"""把 tiny-model.pt 导出为 GGUF，让 Ollama / llama.cpp 可以直接运行。

思路：GGUF 是 llama.cpp 的推理格式 = 元数据（架构/超参/词表）+ 张量（权重）。
我们的模型 (49 参数) 本质是一个「one-hot 查表」= 0 层的 GPT-2：
    hidden = token_embd[token] = padded one_hot(token)   （7 维 one-hot + 9 维 0 = 16 维，为了 16 字节对齐）
    logits = hidden @ output.weight.T = W[token]
但直接写 block_count=0 会让 Ollama 的 llama-quantize 崩，所以补 1 层权重全 0 的「恒等」GPT-2 block。
用 arch="gpt2"、block_count=1 写出 17 个张量即可，不需要训练、不需要编译 llama.cpp。
Ollama 和 LM Studio 的 llama-server 都能直接加载。

运行（在 19-bigram-matrix 目录下）：
    ..\\.venv\\Scripts\\python.exe export_gguf.py
然后任选其一（本目录）：
    ollama create tiny-bigram -f Modelfile
    ollama run tiny-bigram "我"
或把 tiny-model.gguf 放进 LM Studio 的 models 目录直接加载。
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

CTX = 8          # 上下文长度（模型只看当前字，够用即可）
EPS = 1e-5       # LayerNorm 的 eps，必须与 llama.cpp 用的一致
NORM_BIAS = 0.1  # output_norm.bias：让 LayerNorm 后的向量满秩、可逆（见 main）
N_EMBD = 16      # 隐藏维度：必须 >= 4 且是 4 的倍数（F32 每行 N_EMBD*4 字节要是 16 的倍数），
                 # 否则新版 llama.cpp 报 GGML_ASSERT(q->nb[1] % 16 == 0) 直接崩（LM Studio 就是这样）


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 的 byte-level 映射：字节 -> 可打印 unicode 字符。"""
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


def byte_level_token(text: str) -> str:
    """把汉字变成 GPT-2 tokenizer 能识别的 byte-level 写法（「我」-> 'æ\\x88\\x91'）。"""
    table = bytes_to_unicode()
    return "".join(table[b] for b in text.encode("utf-8"))


def build_merges(tokens: list[str]) -> list[str]:
    """为每个多字节 token 生成 BPE 合并规则：'c1 c2' -> 'c1c2 c3' -> ..."""
    merges: list[str] = []
    for tok in tokens:
        prefix = tok[0]
        for ch in tok[1:]:
            merges.append(f"{prefix} {ch}")
            prefix += ch
    return merges


def main() -> None:
    ckpt = torch.load("tiny-model.pt", map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    n = len(vocab)
    # nn.Linear 的权重形状是 (out, in)：logits = one_hot(x) @ W.T，等价于取 W 的第 x 列。
    # 转置一下：W[x]（第 x 行）才是输入第 x 个字时的 7 个分数。
    W = ckpt["model"]["W.weight"].float().T.contiguous()

    # llama.cpp 的 GPT-2 在输出前会对 hidden 做 LayerNorm：
    #   hidden = token_embd[x] -> v_x = LayerNorm(hidden) * gamma + beta
    #   logits = v_x @ output.weight.T
    # 我们要 logits == W[x]（PyTorch: one_hot(x) @ W.T）。
    # 做法：把 one-hot 扩充到 N_EMBD 维（E 是 7x16，每行是一个 padded one-hot），
    # 令 V 的第 x 行 = LayerNorm(E[x])，解 V @ X = W（7x16 乘 16x7），output.weight = X.T。
    # 之前 n_embd=7 时 v_x 零和、秩只有 6 解不出 W，所以把 beta 设为 0.1 补回缺失的方向；
    # 现在 16 维里多出来的 0 填充本身就提供了额外方向，V 满秩（7）。
    E = torch.zeros(n, N_EMBD)
    E[:, :n] = torch.eye(n)
    gamma = torch.ones(N_EMBD)
    beta = torch.full((N_EMBD,), NORM_BIAS)
    V = F.layer_norm(E, (N_EMBD,), gamma, beta, eps=EPS)   # (7, 16)
    X = V.T @ torch.linalg.solve(V @ V.T, W)               # (16, 7)：V @ X == W
    err = (V @ X - W).abs().max().item()
    O = X.T.contiguous()                                   # (7, 16) = (n_vocab, n_embd)
    print(f"V @ X 与 W 的最大误差: {err:.2e}")

    out = Path("tiny-model.gguf")
    writer = gguf.GGUFWriter(str(out), arch="gpt2")
    writer.add_name("tiny-bigram")
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_context_length(CTX)
    writer.add_embedding_length(N_EMBD)
    writer.add_block_count(1)                    # 1 层「恒等」block（权重全 0 = 什么都不做）
    writer.add_feed_forward_length(4 * N_EMBD)   # 64
    writer.add_head_count(1)
    writer.add_layer_norm_eps(EPS)

    # 词表：7 个汉字 -> byte-level token 串
    tokens = [byte_level_token(c) for c in vocab]
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types([gguf.TokenType.NORMAL] * n)
    writer.add_token_merges(build_merges(tokens))
    # 没有专门的结束符：把 EOS 指向「习」(id=0)，生成到「习」就停，刚好是一条句子的结尾
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    writer.add_pad_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    def add(name: str, arr: np.ndarray) -> None:
        writer.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))

    add("token_embd.weight", E.numpy())                 # (7, 16)：查表得到 padded one-hot
    add("position_embd.weight", np.zeros((CTX, N_EMBD)))  # 位置不参与，全 0

    # 唯一的 Transformer Block：全部输出权重为 0 -> 残差分支贡献 0 -> 等价于恒等映射
    z = lambda *shape: np.zeros(shape)
    N = N_EMBD
    add("blk.0.attn_norm.weight", np.ones(N))
    add("blk.0.attn_norm.bias", z(N))
    add("blk.0.attn_qkv.weight", z(3 * N, N))
    add("blk.0.attn_qkv.bias", z(3 * N))
    add("blk.0.attn_output.weight", z(N, N))
    add("blk.0.attn_output.bias", z(N))
    add("blk.0.ffn_norm.weight", np.ones(N))
    add("blk.0.ffn_norm.bias", z(N))
    add("blk.0.ffn_up.weight", z(4 * N, N))
    add("blk.0.ffn_up.bias", z(4 * N))
    add("blk.0.ffn_down.weight", z(N, 4 * N))
    add("blk.0.ffn_down.bias", z(N))

    add("output_norm.weight", gamma.numpy())
    add("output_norm.bias", beta.numpy())
    add("output.weight", O.numpy())                     # 解出来的输出矩阵

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
