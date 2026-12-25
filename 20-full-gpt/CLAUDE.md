# moneynote-gpt

从零训练一个极小 GPT（随机初始化，不加载任何预训练权重），跑通完整流程：
**语料 → 训练 → 保存 → Hugging Face 格式导出 → GGUF（F16 / Q4_K_M）→ Ollama 运行 → 上传 Hugging Face Hub**。

对外发布仓库：`markliu2013/moneynote-gpt`（<https://huggingface.co/markliu2013/moneynote-gpt>）。
**只上传推理文件（release/），不上传源码/语料/训练 checkpoint。**

## 当前阶段：阶段一（最小可跑通）

- 模型：自实现 GPT-2 Decoder（`model.py`），`n_layer=2, n_head=2, n_embd=64, block_size=64`，120,640 参数
- 分词：字节级 tokenizer（256 字节 + EOS，无 BPE，兼容 GPT-2 词表格式），中文 1 字 = 3 token
- 训练：PyTorch，next-token prediction，CPU 即可（几秒）
- 语料：`data/conversations.txt`，60 行中文短对话（1,441 token）
- 训练时不依赖 `transformers` 模型代码；仅在构建发布目录时用 `transformers` 生成 tokenizer.json 并做加载校验

## 目录

```
config.py          模型/训练超参数 + MODEL_NAME = "moneynote-gpt"
tokenizer.py       字节级 tokenizer（encode/decode + 保存 HF 词表文件）
dataset.py         文本 → token 流 → 随机采样 batch
model.py           GPT-2 结构：CausalSelfAttention / MLP / Block / MiniGPT
train.py           训练 + 保存 checkpoint/tiny-gpt.pt + 采样
generate.py        加载 checkpoint 生成文本
export_gguf.py     单独写 F16 GGUF（arch=gpt2）到 release/gguf/moneynote-gpt-f16.gguf
build_release.py   一键生成完整 release/（safetensors + config + tokenizer.json + F16/Q4_K_M GGUF + README）并校验
upload_hf.py       上传 release/ 到 markliu2013/moneynote-gpt（默认 repo-id）
Modelfile          Ollama 导入配置（FROM ./release/gguf/moneynote-gpt-f16.gguf）
data/conversations.txt
MODEL_CARD.md      HF 模型卡源文件（build_release.py 复制为 release/README.md）
checkpoint/        训练产物（内部文件名 tiny-gpt.pt，不上传）
release/           待上传目录（= HF 仓库根目录，生成物，git 忽略）
```

## 环境与流程

- 共用父目录虚拟环境 `../.venv`（Python 3.12，torch CPU），项目内不建 `.venv`
- 依赖：torch、numpy、gguf、huggingface_hub、transformers>=5.0、safetensors

```bash
../.venv/Scripts/python train.py
../.venv/Scripts/python generate.py --prompt "今天天气"
../.venv/Scripts/python build_release.py
ollama create moneynote-gpt -f Modelfile
ollama run moneynote-gpt "今天天气"
set HF_TOKEN=hf_xxx && ../.venv/Scripts/python upload_hf.py
```

## 关键约定（踩过的坑）

- GGUF 直接按 llama.cpp `gpt2` 架构命名写入，张量形状直接传 `nn.Linear` 权重（[out, in]）
- 1D 张量（LayerNorm 权重、bias）必须 F32，2D 权重用 F16，否则 llama.cpp 报 `unsupported types`
- `tokenizer.ggml.merges` 不能为空（gguf-py 会跳过空数组），写入占位 merge `"\u0100 \u0100"`（不在词表，不会生效）
- prompt 用行前缀（如 `今天天气`）；一行 = 一篇文档，完整句后会预测 EOS
- 上传 `/` 到 HF 的 safetensors 需要转换：4 个 Linear 权重转置（HF Conv1D 是 [in, out]）、键名加 `transformer.` 前缀、去掉与 `wte` 共享的 `lm_head.weight`；转换后 `GPT2LMHeadModel` logits 与自实现模型差 ~2e-6
- transformers 5.x 生成 tokenizer.json 用 `GPT2Tokenizer(vocab=dict, merges=[])`（旧 `vocab_file=` 参数会得到空词表），保存后把 `tokenizer_class` 设为 `GPT2TokenizerFast`、`model_max_length=64`
- Q4_K_M 用 `ollama create --quantize q4_K_M` 生成，再从 `~/.ollama/models` 的 manifest/blob 复制出 GGUF；`n_embd=64` 不满足 K-quant 256 分块，实际会回退成 Q4_K/Q6_K/Q5_0/Q8_0 混合（Ollama 仍标 Q4_K_M）
- `upload_hf.py` 默认 repo `markliu2013/moneynote-gpt`、目录 `release/`，上传前校验 7 个必需文件，忽略 `.gitkeep`；不改用户凭据
- 旧的 `export/` 目录已废弃（清空只留 `.gitkeep`）

## 验证

- loss 由 5.58 降到 ~0.10（600 步）
- `generate.py` 能续写：`今天天气`→`今天天气很好。`、`人工`→`人工智能是计算机科学的一个重要领域。`
- `build_release.py` 自动校验 tokenizer roundtrip、GPT2LMHeadModel logits、两 GGUF 元数据；实测参数 120,640
- Ollama `moneynote-gpt` 能加载 F16 与 Q4_K_M 两个 GGUF 并续写（`今天天气`→`很好。`）

## 后续

阶段二/三：扩语料（100–500 → 1k–10k 条）、调模型规模/层数/头数、指令微调；
HF 上传尚未实际执行（缺 HF write token，执行 `set HF_TOKEN=hf_xxx` 后运行 `upload_hf.py`）。
