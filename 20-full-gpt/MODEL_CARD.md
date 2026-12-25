---
license: mit
language:
  - zh
library_name: transformers
pipeline_tag: text-generation
tags:
  - gpt2
  - gguf
  - from-scratch
  - tiny
  - chinese
---

# moneynote-gpt

一个**从零训练**（随机初始化、不加载任何预训练权重）的极小 GPT-2 风格语言模型。
项目目的是跑通大模型的完整生命周期：
**语料 → 训练 → 保存 → Hugging Face 格式导出 → GGUF 量化 → Ollama / LM Studio 运行 → 发布**。

> 这是一个教学/流程验证用的小模型，不是可用的对话助手。它只学到 60 行小语料的统计规律，
> 会复述语料里的句子，不能真正理解或回答问题。

## 文件清单

| 文件 | 大小 | 用途 |
|---|---|---|
| `model.safetensors` | 485,192 字节 | 原始训练权重（fp32），可直接用 `transformers` 的 `GPT2LMHeadModel` 加载 |
| `config.json` | 架构配置 | HF GPT-2 配置（层数、维度、词表等） |
| `tokenizer.json` | 字节级分词器 | 256 个字节 token + 1 个 EOS，无 BPE merge |
| `tokenizer_config.json` | 分词器配置 | 特殊 token、`model_max_length=64` |
| `gguf/moneynote-gpt-f16.gguf` | 250,752 字节 | **F16 GGUF**，高精度推理（llama.cpp / Ollama / LM Studio） |
| `gguf/moneynote-gpt-q4_k_m.gguf` | 111,136 字节 | **Q4_K_M 预设量化 GGUF**，体积更小（实际张量构成见“量化方式”） |
| `README.md` | 本模型卡 | 说明文档 |

本仓库只发布推理与加载所需的权重、配置、分词器和说明，**不包含训练/推理源码**。

## 模型架构

| 项目 | 取值 |
|---|---|
| 模型类型 | GPT-2 decoder-only（自实现，不依赖 `transformers` 模型代码训练） |
| `n_layer`（层数） | 2 |
| `n_head`（注意力头数） | 2 |
| `n_embd`（隐藏维度） | 64 |
| `n_inner`（FFN 维度） | 256 |
| `n_positions` / 上下文长度 | 64（字节级 token） |
| 词表大小 | 257（256 字节 + `<|endoftext|>`） |
| LayerNorm epsilon | 1e-5 |
| 激活函数 | GELU（tanh 近似） |
| 位置编码 | 可学习绝对位置编码（64 × 64） |
| 权重共享 | 是，`lm_head` 与 `wte` 共享 |

## 参数量

**120,640**（约 0.12M）。词嵌入 `wte` 与输出层 `lm_head` 共享权重，`lm_head.weight` 不重复保存；
`model.safetensors` 含 28 个张量，约 485 KB（fp32）。

## 训练数据来源

- 来源：项目自带的手工构造中文短对话语料 `data/conversations.txt`（不随本仓库发布）
- 内容：**60 行短对话/短句**，UTF-8 共 1,441 字节
- 切分：每行末尾加 EOS，共 **1,441 个 token**（中文 1 个汉字 = 3 个 UTF-8 字节 = 3 token）
- 仅用于教学流程演示，不代表真实用户数据

## 训练方法

- **从零训练**：随机初始化全部权重，不使用任何预训练模型或预训练权重
- 目标：next-token prediction（因果语言建模），上下文长度 64
- 优化器：AdamW，学习率 `3e-3`，weight decay `0.01`，梯度裁剪 `1.0`
- 批次与步数：`batch_size=16`，训练 `600` 步，`seed=42`
- 硬件：CPU（PyTorch），训练耗时约 4.8 秒
- 结果：loss 从 **5.577** 降到 **0.102**
- 导出：按 GPT-2 结构转换导出为 Hugging Face 格式与本仓库的两个 GGUF 文件

## 量化方式

- **`moneynote-gpt-f16.gguf`**：由自实现 GPT-2 结构按 llama.cpp `gpt2` 架构直接写出的 GGUF（`MOSTLY_F16`）。
  按 llama.cpp 要求，2D 矩阵权重用 F16，LayerNorm/bias 等 1D 张量保持 F32。
- **`moneynote-gpt-q4_k_m.gguf`**：用 Ollama（0.32.14）的 `ollama create --quantize q4_K_M`
  对 F16 GGUF 量化得到（`Q4_K_M` 是 llama.cpp 的量化预设，各张量类型可以不同）。
  由于本模型 `n_embd=64`、部分矩阵行宽只有 64/192，不满足 K-quant 所需的 256 元素分块，
  llama.cpp 会自动回退到较小粒度类型；**实际构成**：

  | GGUF 类型 | 张量数 | 说明 |
  |---|---|---|
  | `Q4_K` | 1 | 部分 FFN 权重 |
  | `Q6_K` | 1 | 部分 FFN 权重 |
  | `Q5_0` | 5 | 注意力/FFN 权重（维度不足 256 时的回退） |
  | `Q8_0` | 2 | token embedding 等 |
  | `F16` | 1 | 位置编码权重 |
  | `F32` | 18 | 1D LayerNorm/bias 等保持全精度 |

  即文件名沿用 llama.cpp 的 `Q4_K_M` 预设命名，但内容为上述混合量化格式。

## 如何使用 Ollama

仓库内不包含 `Modelfile`，可自行新建（以 F16 为例，约 245 KB；也可把 `FROM` 换成 q4 文件）：

```bash
cat > Modelfile <<'EOF'
FROM ./gguf/moneynote-gpt-f16.gguf
TEMPLATE """{{ .Prompt }}"""
PARAMETER temperature 0.8
PARAMETER top_k 40
PARAMETER num_ctx 64
EOF

ollama create moneynote-gpt -f Modelfile
ollama run moneynote-gpt "今天天气"
```

- 非交互模式不回显 prompt，上面命令只输出续写部分，例如 `很好。`
- 使用 Q4_K_M：把 `FROM ./gguf/moneynote-gpt-f16.gguf` 改成
  `FROM ./gguf/moneynote-gpt-q4_k_m.gguf` 后重新 `ollama create`
- 提示词请用**半句/行前缀**（如 `今天天气`、`人工`、`我叫`）；完整句子会直接预测 EOS 而停止
- 交互式运行：`ollama run moneynote-gpt`，输入 `/exit` 退出

## 如何使用 LM Studio

1. 下载 GGUF：发布后可在 LM Studio 的模型搜索中搜索 `markliu2013/moneynote-gpt` 直接下载；
   也可以把本仓库的 `gguf/moneynote-gpt-q4_k_m.gguf`（体积更小，推荐）或
   `gguf/moneynote-gpt-f16.gguf` 下载到本地，在 **My Models** 中导入/拖入该 GGUF 文件。
2. 加载模型后把 **Context Length 设为 64**（这是模型训练时的上下文长度，
   64 个字节约等于 21 个汉字，不要调大）。
3. 这是基础续写模型，**没有指令/对话模板**：在预设中选择无模板的纯补全方式（或关闭对话模板），
   直接输入半句前缀（如 `今天天气`），不要用问答/系统提示格式。
4. 推荐采样参数：temperature `0.8`、top-k `40`、最大生成长度 64 以内。

## 局限性

- **规模极小**：仅 120,640 参数，训练语料只有 60 行，只能复述训练语料里的短句，
  无法进行真正的对话、推理或知识问答
- **中文按字节切分**：没有 BPE 合并，1 个汉字 = 3 token，上下文 64 token 约 21 个汉字
- **仅支持续写**：完整句子作为 prompt 会立刻输出 EOS；请使用行前缀
- 量化版本（Q4_K_M）输出可能与 F16 有细微差异

## 复现

训练、导出与量化所需源码不随本仓库发布。本仓库的发布文件由项目脚本
`build_release.py` 统一生成：`model.safetensors`、`config.json`、
`tokenizer.json`、`tokenizer_config.json`、`gguf/` 下两个 GGUF 文件与本 README。

## 许可

MIT（front matter 为 `license: mit`）。
