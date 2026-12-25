# tiny-gpt (from scratch)

自己实现并训练的一个极小 GPT（约 10 万参数），跑通完整流程：
**语料 → 训练 → 保存 → GGUF → Ollama 运行 → 上传 Hugging Face Hub**。

不加载任何预训练权重，不依赖 transformers 的模型代码；只用 PyTorch 写 GPT-2 结构。

## 目录

```
config.py         模型/训练超参数
tokenizer.py      字节级分词器（256 字节 + EOS，兼容 GPT-2 词表格式）
dataset.py        语料 → token 流 → 随机采样 batch
model.py          GPT-2 结构（Embedding / Attention / MLP / Block / MiniGPT）
train.py          随机初始化 + 训练 + 保存 checkpoint + 采样
generate.py       加载 checkpoint 生成文本
export_gguf.py    导出 export/tiny-gpt.gguf（arch=gpt2，直接写 GGUF）
upload_hf.py      上传 export/ 到 Hugging Face Hub
Modelfile         Ollama 导入配置
data/conversations.txt   约 50 条短对话语料（第一阶段）
checkpoint/       训练产物
export/           GGUF 与上传文件
```

## 快速开始

> 完整命令与参数说明见 [COMMANDS.md](COMMANDS.md)。

```bash
# 使用父目录的共享虚拟环境 ../.venv（Python 3.12 + torch CPU），项目内不再单独建 .venv
../.venv/Scripts/python -m pip install -r requirements.txt   # 仅在缺依赖时需要

../.venv/Scripts/python train.py                 # 训练并保存 checkpoint/tiny-gpt.pt
../.venv/Scripts/python generate.py --prompt "今天天气"
../.venv/Scripts/python export_gguf.py           # 生成 export/tiny-gpt.gguf

ollama create tiny-gpt -f Modelfile
ollama run tiny-gpt "今天天气"

set HF_TOKEN=hf_xxx             # 需要 write 权限的 token
../.venv/Scripts/python upload_hf.py --repo-id <你的用户名>/tiny-gpt
```

## 验证

- `train.py` 会打印 loss（应持续下降）并采样输出，同时写入 `checkpoint/loss.csv`、`checkpoint/samples.txt`
- `generate.py` 可独立验证保存/加载
- Ollama 能加载 GGUF 并接着提示词生成文本

### 本机实测（2026-12-25，CPU）

- 参数 120,640；语料 1,441 token；600 步 / 4.8 秒；loss 5.577 → 0.098
- `generate.py`：
  - `今天天气` → `今天天气很好。`
  - `人工` → `人工智能是计算机科学的一个重要领域。`
  - `我叫` → `我叫小明。`
- `ollama run tiny-gpt`：`今天天气` → `很好。`；`我叫` → `小明。`（非交互模式不回显 prompt，只输出续写部分）

提示：语料里一行是一条独立文本（行尾是 EOS），所以用完整句子当 prompt 时模型会直接输出 EOS；要用半句/前缀（如 `今天天气`、`人工`）才能看到续写。

## 说明

- 分词器按 UTF-8 字节切分（无 BPE），所以是“字符级”的变体：每个字节一个 token，中文 1 字 = 3 token
- 模型结构与 GPT-2 一致（Pre-LN、GELU-tanh、可学习位置编码、权重共享），因此可直接写 `arch=gpt2` 的 GGUF 给 Ollama
- 第一阶段只追求流程达标；之后扩语料、调大模型、做指令微调
