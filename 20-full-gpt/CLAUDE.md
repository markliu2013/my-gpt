# mini-gpt

从零训练一个极小 GPT（随机初始化，不加载任何预训练权重），跑通完整流程：
**语料 → 训练 → 保存 → GGUF → Ollama 运行 → 上传 Hugging Face Hub**。

## 当前阶段：阶段一（最小可跑通）

- 模型：自实现 GPT-2 Decoder（`model.py`），`n_layer=2, n_head=2, n_embd=64, block_size=64`，约 12 万参数
- 分词：字节级 tokenizer（256 字节 + EOS，无 BPE，兼容 GPT-2 词表格式），中文 1 字 = 3 token
- 训练：PyTorch，next-token prediction，CPU 即可（几秒）
- 语料：`data/conversations.txt`，约 50 行短对话（第一阶段 10–50 条量级）
- 不依赖 `transformers` 模型代码；不加载预训练权重

## 目录

```
config.py          模型/训练超参数
tokenizer.py       字节级 tokenizer（encode/decode + 保存 HF 词表文件）
dataset.py         文本 → token 流 → 随机采样 batch
model.py           GPT-2 结构：CausalSelfAttention / MLP / Block / MiniGPT
train.py           训练 + 保存 checkpoint/tiny-gpt.pt + 采样
generate.py        加载 checkpoint 生成文本
export_gguf.py     直接写 export/tiny-gpt.gguf（arch=gpt2）+ 词表/config/README
upload_hf.py       上传 export/ 到 Hugging Face Hub
Modelfile          Ollama 导入配置（FROM ./export/tiny-gpt.gguf, TEMPLATE 原样 prompt）
data/conversations.txt
MODEL_CARD.md      HF 模型卡
```

## 环境与流程

- 共用父目录虚拟环境 `../.venv`（Python 3.12，torch CPU），项目内不建 `.venv`

```bash
../.venv/Scripts/python train.py
../.venv/Scripts/python generate.py --prompt "今天天气"
../.venv/Scripts/python export_gguf.py
ollama create tiny-gpt -f Modelfile
ollama run tiny-gpt "今天天气"
set HF_TOKEN=hf_xxx && ../.venv/Scripts/python upload_hf.py --repo-id <user>/tiny-gpt
```

## 关键约定（踩过的坑）

- GGUF 直接按 llama.cpp `gpt2` 架构命名写入，张量形状直接传 `nn.Linear` 权重（[out, in]）
- 1D 张量（LayerNorm 权重、bias）必须 F32，2D 权重用 F16，否则 llama.cpp 报 `unsupported types`
- `tokenizer.ggml.merges` 不能为空（gguf-py 会跳过空数组），写入占位 merge `"\u0100 \u0100"`（不在词表，不会生效）
- prompt 用行前缀（如 `今天天气`）；一行 = 一篇文档，完整句后会预测 EOS
- `upload_hf.py` 需要 `HF_TOKEN`（write 权限）和 `--repo-id`；不改用户凭据

## 验证

- loss 由 5.58 降到 ~0.10（600 步）
- `generate.py` 能续写：`今天天气`→`今天天气很好。`、`人工`→`人工智能是计算机科学的一个重要领域。`
- Ollama `tiny-gpt` 加载 GGUF 并输出续写（`今天天气`→`很好。`）

## 后续

阶段二/三：扩语料（100–500 → 1k–10k 条）、调模型规模/层数/头数、指令微调；HF 上传尚未实际执行（缺 HF token/用户名）
