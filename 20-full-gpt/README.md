# moneynote-gpt（从零训练的极小 GPT）

自实现并训练的一个极小 GPT（120,640 参数），跑通完整发布流程：
**语料 → 训练 → 保存 → Hugging Face 格式导出 → GGUF（F16 / Q4_K_M）→ Ollama 运行 → 上传 Hugging Face Hub**。

不加载任何预训练权重，不依赖 `transformers` 的模型代码；只用 PyTorch 写 GPT-2 结构。
发布仓库：<https://huggingface.co/markliu2013/moneynote-gpt>（只发布推理文件，不上传源码）。

## 目录

```
config.py           模型/训练超参数 + 对外模型名 MODEL_NAME = "moneynote-gpt"
tokenizer.py        字节级分词器（256 字节 + EOS，兼容 GPT-2 词表格式）
dataset.py          语料 → token 流 → 随机采样 batch
model.py            GPT-2 结构（Embedding / Attention / MLP / Block / MiniGPT）
train.py            随机初始化 + 训练 + 保存 checkpoint + 采样
generate.py         加载 checkpoint 生成文本
export_gguf.py      单独导出 F16 GGUF（arch=gpt2，直接写 GGUF）
build_release.py    一键生成完整 release/（safetensors、tokenizer.json、F16+Q4_K_M GGUF、README）
upload_hf.py        上传 release/ 到 Hugging Face Hub（默认 markliu2013/moneynote-gpt）
Modelfile           Ollama 导入配置（FROM ./release/gguf/moneynote-gpt-f16.gguf）
MODEL_CARD.md       HF 模型卡源文件（build_release.py 复制为 release/README.md）
data/conversations.txt   60 行中文短对话语料
checkpoint/         训练产物（tiny-gpt.pt 是内部文件名，不上传）
release/            待上传目录（内容 = HF 仓库根目录，生成物，git 忽略）
```

### release/ 结构（= Hugging Face 仓库内容）

```
release/
├── README.md                          模型卡（源文件 MODEL_CARD.md）
├── config.json                        HF GPT2Config
├── tokenizer.json                     字节级 GPT-2 分词器（生成）
├── tokenizer_config.json
├── model.safetensors                  原始 fp32 权重（由 checkpoint 转换）
└── gguf/
    ├── moneynote-gpt-f16.gguf         F16 GGUF（250,752 字节）
    └── moneynote-gpt-q4_k_m.gguf      Ollama 量化 Q4_K_M（111,136 字节）
```

## 快速开始

> 完整命令与参数说明见 [COMMANDS.md](COMMANDS.md)；从训练到发布的端到端操作手册见 [OPERATIONS.md](OPERATIONS.md)。

```bash
# 使用父目录的共享虚拟环境 ../.venv（Python 3.12 + torch CPU），项目内不再单独建 .venv
../.venv/Scripts/python -m pip install -r requirements.txt   # 仅在缺依赖时需要

../.venv/Scripts/python train.py                 # 训练并保存 checkpoint/tiny-gpt.pt
../.venv/Scripts/python generate.py --prompt "今天天气"

# 生成 release/：safetensors + config + tokenizer.json + 两个 GGUF + README，并自动校验
../.venv/Scripts/python build_release.py

ollama create moneynote-gpt -f Modelfile
ollama run moneynote-gpt "今天天气"

set HF_TOKEN=hf_xxx             # 需要 write 权限的 token（或先执行 ../.venv/Scripts/hf.exe auth login）
../.venv/Scripts/python upload_hf.py      # 默认上传 release/ 到 markliu2013/moneynote-gpt；逐文件进度 + 日志 upload_hf.log
```

## 验证

- `train.py` 会打印 loss（应持续下降）并采样输出，同时写入 `checkpoint/loss.csv`、`checkpoint/samples.txt`
- `generate.py` 可独立验证保存/加载
- `build_release.py` 会自动验证：
  - `model.safetensors` 用 `transformers` 的 `GPT2LMHeadModel` 加载成功，与自实现模型 logits 最大差约 2.4e-6，参数量 120,640
  - `tokenizer.json` 用 `AutoTokenizer` 加/解码与 `ByteTokenizer` 一致
  - 两个 GGUF 的 arch/name/张量类型统计：f16 为 `F16:10 + F32:18`；q4_k_m 为 `Q4_K:1 + Q6_K:1 + Q5_0:5 + Q8_0:2 + F16:1 + F32:18`（混合量化，因 64 维不满足 K-quant 的 256 分块自动回退）
- Ollama 能加载两个 GGUF 并续写

### 本机实测（2026-12-25，CPU）

- 模型参数量 120,640；语料 60 行 / 1,441 token；600 步 / 约 4.8 秒；loss 5.577 → 0.102
- `generate.py`：
  - `今天天气` → `今天天气很好。`
  - `人工` → `人工智能是计算机科学的一个重要领域。`
  - `我叫` → `我叫小明。`
- `build_release.py` 实测产物：
  - `release/model.safetensors` 485,192 字节；`config.json` 456 字节
  - `release/tokenizer.json` 5,399 字节；`tokenizer_config.json` 343 字节
  - `release/gguf/moneynote-gpt-f16.gguf` 250,752 字节；`moneynote-gpt-q4_k_m.gguf` 111,136 字节
- `ollama create moneynote-gpt -f Modelfile` + `ollama run moneynote-gpt "今天天气"` → `很好。`（q4 文件同样实测输出 `很好。`）

提示：语料里一行是一条独立文本（行尾是 EOS），所以用完整句子当 prompt 时模型会直接输出 EOS；要用半句/前缀（如 `今天天气`、`人工`）才能看到续写。

## 说明

- 分词器按 UTF-8 字节切分（无 BPE），所以是“字符级”的变体：每个字节一个 token，中文 1 字 = 3 token
- 模型结构与 GPT-2 一致（Pre-LN、GELU-tanh、可学习位置编码、权重共享），因此可直接写 `arch=gpt2` 的 GGUF 给 Ollama，也能转换成 transformers 可直接加载的 `model.safetensors`
- 对外发布统一用 `moneynote-gpt`；训练产物 `checkpoint/tiny-gpt.pt` 与数据集名保持内部原名，不上传
- 旧的 `export/` 目录已废弃清空（只留 `.gitkeep`），所有发布产物由 `build_release.py` 写入 `release/`
- 上传到 HF 需要 write 权限的 `HF_TOKEN`；仓库已存在（`markliu2013/moneynote-gpt`），`upload_hf.py` 会直接上传并覆盖空的占位 README
- 第一阶段只追求流程达标；之后扩语料、调大模型、做指令微调
