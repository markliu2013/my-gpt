# My GPT — 从零训练一个自己的 GPT

> 项目目标：从零开始学习大语言模型的原理，并亲手实现、训练一个属于自己的 GPT 模型。不是简单调用现成的 AI API，而是理解模型的底层原理、训练过程以及文本生成机制。

---

## 1. 项目目标

本项目以学习为核心，通过逐步编写代码、运行实验、分析结果的方式，从机器学习基础出发，最终实现一个小型 GPT 语言模型。

学习目标：

- 理解语言模型的工作原理。
- 理解文本如何转换为模型可以处理的数字。
- 理解 Token、Embedding、向量、矩阵之间的关系。
- 理解神经网络如何学习。
- 理解损失函数、梯度下降、反向传播。
- 理解模型为什么能够预测下一个 Token。
- 理解 Transformer 的结构和工作原理。
- 手动实现 Self-Attention 和 Multi-Head Attention。
- 实现 Transformer Block。
- 实现 GPT 模型。
- 使用自己的训练数据训练 GPT。
- 实现文本生成。
- 理解大语言模型预训练、指令微调以及对齐的基本过程。

最终目标是：

**从数学原理到代码实现，亲手构建一个可以根据上下文生成文本的小型 GPT 模型。**

本项目不以训练出能够达到 ChatGPT 水平的模型为目标，而是通过小规模训练实验，理解 ChatGPT / GPT 的核心技术原理，并具备独立阅读、理解和实现大语言模型的能力。

---

## 2. 学习原则

整个项目必须遵循以下学习原则。

### 2.1 从原理开始，而不是直接使用封装好的模型

不要直接使用 Hugging Face 上已经训练好的 GPT 模型作为学习的主要方式。

学习过程中，核心算法和模型结构尽量自行实现。

允许使用 PyTorch 提供的基础能力，例如：

- Tensor
- 矩阵运算
- 自动求导
- 基础神经网络计算
- 优化器
- 损失函数

但对于核心学习内容，必须理解其内部原理，不能仅通过调用现成 API 完成而跳过学习。

例如：

- Attention 不能只调用现成的 MultiheadAttention 而不理解计算过程。
- Transformer 不能只调用现成的 Transformer 模型。
- GPT 不能只加载别人训练好的模型。
- 训练过程不能只调用一个封装好的 Trainer 而不理解训练循环。

在理解原理之后，可以对比 PyTorch 或其他框架的标准实现。

### 2.2 一次只学习一个知识点

不要一次讲解大量复杂概念。

每个阶段按照以下顺序进行：

1. 提出一个问题。
2. 解释为什么需要解决这个问题。
3. 通过简单的例子理解。
4. 使用数学表达式解释。
5. 编写代码实现。
6. 运行代码。
7. 分析运行结果。
8. 理解该技术解决了什么问题。
9. 确认理解后再进入下一个知识点。

如果一个概念没有理解，应该换一种方式解释，使用更简单的例子，必要时回到数学基础。

### 2.3 尽可能从问题的产生过程学习

学习机器学习和大语言模型时，不仅要知道某个技术是什么，还要理解：

- 为什么会产生这个技术？
- 之前的方法存在什么问题？
- 它解决了什么问题？
- 为什么这样设计？
- 如果没有这个设计，会出现什么情况？

例如学习 Attention 时，不应该直接讲 Attention 的公式，而应该先理解：

- 传统模型处理文本时遇到了什么问题？
- 为什么模型需要关注不同位置的信息？
- 为什么需要 Query、Key、Value？
- 为什么需要计算相似度？
- 为什么使用 Softmax？
- Attention 计算的结果代表什么？

学习 Transformer 时也遵循相同的原则。

### 2.4 所有代码都必须能够在当前电脑运行

本项目以当前实际电脑配置为基础进行学习和实验。

不使用必须依赖 NVIDIA GPU 的代码。

所有实验尽量使用 CPU，控制模型规模、数据量、Batch Size、上下文长度和训练时间。

如果某个实验计算量较大，优先缩小模型规模，而不是要求升级硬件。

---

## 3. 当前电脑与开发环境

### 硬件

| 项目 | 配置 |
|---|---|
| CPU | Intel Core i7-12700 |
| CPU 核心 | 12 核 / 20 线程 |
| 内存 | 32 GB DDR4 3200 双通道 |
| GPU | 无独立显卡 |
| 核显 | Intel UHD Graphics 770 |
| 硬盘 | Samsung 980 PRO NVMe SSD |
| 操作系统 | Windows 11 Pro 64 位 |

### 软件环境

| 项目 | 配置 |
|---|---|
| Python | 3.12（项目虚拟环境） |
| PyTorch | 2.15.0（已安装） |
| 训练设备 | CPU |
| GPU 加速 | 不使用 CUDA |
| 开发终端 | Windows CMD |
| 项目目录 | `E:\Work\my-gpt` |
| Python 虚拟环境 | `E:\Work\my-gpt\.venv` |

当前 Python 虚拟环境路径：

```text
E:\Work\my-gpt\.venv\Scripts\python.exe
```

注意：系统中原先也存在 Python 3.10，但本项目使用独立虚拟环境中的 Python 3.12，不需要修改或依赖系统 Python。

所有命令默认使用 Windows CMD。除非特别说明，不使用 Linux、macOS 或 PowerShell 专属命令。

### 当前项目目录规划

```text
E:\Work\my-gpt
│
├── .venv/                     # Python 独立虚拟环境
├── CLAUDE.md                  # 项目学习路线及 AI 协作规范
│
├── 01-basics/                 # 数学及机器学习基础
├── 02-neural-network/         # 神经网络
├── 03-language-model/         # 语言模型基础
├── 04-tokenization/           # Tokenization
├── 05-embedding/              # Embedding
├── 06-attention/              # Attention
├── 07-transformer/            # Transformer
├── 08-gpt/                   # GPT 模型
├── 09-training/               # 模型训练
├── 10-finetuning/             # 微调实验
├── data/                      # 训练数据
├── checkpoints/                 # 模型权重
└── experiments/                 # 实验记录
```

目录可以随着学习进度逐步创建，不需要一次性建立所有目录。

实际已创建的目录（与上面的规划不完全一致，以实际为准）：

```text
01-basics/       PyTorch 基础实验（Tensor、点积、矩阵乘法、线性回归、逻辑回归、感知器）
02-mnist/       手写数字识别（MNIST）实验
03-bigram/       阶段一：字符级 Bigram 神经语言模型
04-char-gpt/     阶段二：字符级 GPT（Transformer）
05-attention/    Attention 手算与注意力头分析
06-kv-cache/     KV cache / 推理优化
19-bigram-matrix/ V1 单字预测最小模型：7x7 矩阵 W=TinyModel（one_hot→Linear, bias=False, 49 参数），train.py 训练保存 tiny-model.pt，predict.py 独立加载预测，export_gguf.py 手写 GPT-2 架构 GGUF + Modelfile → Ollama 运行（ollama create tiny-bigram）
```

---

## 4. 整体学习路线

学习路线分为六个阶段。

---

# 第一阶段：机器学习和神经网络基础

目标：理解模型为什么能够从数据中学习。

已经接触过的内容：

- 向量
- 点积
- 矩阵乘法
- 损失函数
- 线性回归
- 逻辑回归
- 感知器
- 神经网络
- 深度学习

接下来需要通过 PyTorch 实验进一步巩固。

### 学习内容

#### 1. Tensor

理解：

- Python 数字和 Tensor 的区别。
- 标量、向量、矩阵以及多维 Tensor。
- Tensor 的形状（Shape）。
- Tensor 的维度（Dimension）。
- Tensor 运算。
- 矩阵乘法。
- Tensor 如何表示模型输入、参数和输出。

#### 2. 自动求导

理解：

- 什么是计算图。
- 什么是导数。
- 什么是梯度。
- `requires_grad=True` 的作用。
- `backward()` 的作用。
- `grad` 的含义。
- PyTorch 如何自动计算梯度。

#### 3. 梯度下降

理解：

- 模型参数是什么？
- 参数为什么需要更新？
- 梯度如何决定参数更新方向？
- 学习率是什么？
- 学习率过大或过小会发生什么？
- 什么是优化器？

#### 4. 神经网络训练

手动实现一个简单的神经网络训练过程。

理解：

- 输入
- 权重
- 偏置
- 前向传播
- 预测
- 损失
- 反向传播
- 参数更新
- 训练循环

本阶段完成后，应能够独立编写一个简单的神经网络训练程序，而不是仅仅使用模型。

---

# 第二阶段：理解语言模型

目标：理解 GPT 为什么可以通过预测下一个 Token 学习语言。

### 1. 语言模型的本质

学习：

- 什么是语言模型？
- 什么是概率？
- 为什么语言模型可以预测下一个 Token？
- 什么是条件概率？
- 什么是联合概率？
- 为什么语言生成可以拆分成连续的预测过程？

核心思想：

给定已有上下文，预测下一个 Token。

例如：

```text
输入：今天天气
预测：很好
```

模型学习的是：

```text
P(下一个 Token | 已有上下文)
```

逐步理解语言模型如何将一句话的概率拆分为多个连续预测过程。

### 2. 从字符级语言模型开始

最初不使用复杂 Tokenizer。

先使用字符级语言模型进行实验。

例如：

```text
我喜欢学习人工智能
```

将字符映射为数字：

```text
我 -> 0
喜 -> 1
欢 -> 2
学 -> 3
习 -> 4
人 -> 5
工 -> 6
智 -> 7
能 -> 8
```

通过构建训练样本，让模型学习：

```text
输入：我
目标：喜
```

```text
输入：我喜
目标：欢
```

```text
输入：我喜欢
目标：学
```

理解语言模型的训练样本如何构建。

### 3. 训练第一个语言模型

实现：

- 训练文本读取
- 字符词表
- 字符与数字映射
- 训练样本生成
- 输入与目标
- 模型预测
- Loss
- 参数更新
- 训练循环
- 模型保存
- 文本生成

首先实现简单模型，后续再升级为 Transformer。

---

# 第三阶段：Tokenization 和 Embedding

目标：理解文字如何进入神经网络，以及模型如何表示语言。

### 1. Tokenization

学习：

- 为什么需要 Token？
- 字符级 Tokenization。
- 词级 Tokenization。
- 子词 Tokenization。
- BPE 基本思想。
- Token ID。
- Vocabulary。
- Token 数量对模型的影响。

理解：

```text
文本
↓
Tokenizer
↓
Token
↓
Token ID
↓
Tensor
↓
模型
```

### 2. Embedding

学习：

- 为什么数字 ID 本身不能表达语义？
- 为什么需要向量表示？
- Embedding 的本质是什么？
- Embedding Matrix 是什么？
- Embedding 如何通过训练不断更新？
- 不同 Token 的向量如何逐渐形成关系？

通过代码实现一个简单的 Embedding 层，并观察训练过程中向量的变化。

理解：

```text
Token ID
    ↓
Embedding Lookup
    ↓
向量
    ↓
神经网络
```

重点理解：

Embedding 并不是人工规定每个词的含义，而是模型通过训练学习每个 Token 的向量表示。

---

# 第四阶段：理解 Attention

目标：理解 GPT 最重要的核心技术之一。

在进入 Attention 之前，必须先理解语言模型为什么需要上下文信息。

例如：

```text
苹果很好吃。
苹果公司的产品很好用。
```

同一个词，在不同上下文中可能代表不同含义。

模型需要利用上下文中的其他信息，判断当前 Token 应该如何理解。

### 学习顺序

1. 为什么需要上下文？
2. 为什么模型需要关注其他 Token？
3. 什么是相似度？
4. 什么是 Query？
5. 什么是 Key？
6. 什么是 Value？
7. Query 和 Key 如何计算相似度？
8. 为什么需要 Softmax？
9. Attention 权重代表什么？
10. Attention 如何加权 Value？
11. Attention 的数学公式。
12. 使用 Python 实现简单 Attention。
13. 使用 PyTorch 实现 Attention。
14. 理解 Self-Attention。
15. 理解 Causal Attention。
16. 理解 Mask。
17. 理解 Multi-Head Attention。

必须自行实现 Attention 的核心计算过程，不能直接使用封装好的 Attention 模块作为学习替代品。

核心公式：

```text
Attention(Q, K, V)
    = Softmax(QKᵀ / √dₖ) V
```

需要逐步理解公式中的每一项，而不是只记住公式。

---

# 第五阶段：实现 Transformer 和 GPT

目标：自己编写 GPT 模型的核心结构。

### 1. Positional Encoding

理解：

- 为什么模型需要位置信息？
- 为什么 Token 顺序很重要？
- 如何让模型知道不同 Token 的位置？
- 位置编码的基本实现。
- 可学习位置 Embedding。

### 2. Transformer Block

逐步实现：

- Token Embedding
- Positional Embedding
- Causal Self-Attention
- Multi-Head Attention
- Feed Forward Network
- Layer Normalization
- Residual Connection
- Dropout

理解每个组件存在的原因。

### 3. GPT 架构

逐步组合：

```text
输入 Token
    ↓
Token Embedding
    ↓
Positional Embedding
    ↓
Transformer Block
    ↓
Transformer Block
    ↓
Transformer Block
    ↓
Layer Normalization
    ↓
Linear
    ↓
Logits
    ↓
概率分布
    ↓
预测下一个 Token
```

实现一个小型 GPT。

根据当前电脑 CPU 和内存限制，合理设置：

- Embedding Dimension
- Transformer 层数
- Attention Heads
- Context Length
- Batch Size
- Vocabulary Size

不追求模型参数量，而是确保能够观察、理解和完成训练。

---

# 第六阶段：训练 GPT 和理解大语言模型

目标：完整理解一个 GPT 模型从数据到生成的全过程。

### 1. 训练数据

学习：

- 数据采集。
- 数据清洗。
- 数据去重。
- 数据格式。
- 训练集与验证集。
- 数据质量对模型的影响。

首先使用自己编写的简单文本数据，之后再尝试更大的公开数据集。

### 2. 预训练

理解：

- 什么是预训练？
- 为什么 GPT 需要大量数据？
- 训练目标是什么？
- 什么是 Next Token Prediction？
- 什么是 Cross Entropy Loss？
- 为什么模型参数需要不断更新？
- 如何评估模型？
- 如何观察 Loss？
- 如何保存 Checkpoint？

### 3. 文本生成

实现：

- 自回归生成。
- Greedy Decoding。
- Temperature。
- Top-K Sampling。
- Top-P Sampling。

理解为什么同一个模型可以生成不同内容，以及这些参数如何改变生成行为。

### 4. 指令微调（SFT）

在小型 GPT 预训练完成之后，进一步理解：

- 为什么预训练模型不一定能够直接回答用户问题？
- 什么是指令数据？
- 如何构建指令数据？
- 什么是监督微调？
- 如何训练模型理解问答格式？
- 如何让模型学习遵循指令？

在资源允许的范围内，尝试对自己的小型模型进行指令微调。

### 5. 对齐与偏好学习

理解 ChatGPT 与基础 GPT 之间的差异。

学习：

- 什么是模型对齐？
- 什么是人类偏好？
- 什么是 RLHF？
- 什么是 Reward Model？
- 什么是 DPO？
- 为什么模型不仅需要预测正确的文本，还需要遵循人类期望？

这一阶段以原理学习为主，CPU 上不一定完成完整规模的 RLHF 实验。

---

## 5. 最终项目成果

完成整个学习路线后，项目最终应具备以下能力。

### 5.1 自己实现 GPT

能够独立编写：

- Tokenizer（至少实现简单版本）
- Vocabulary
- Token Embedding
- Position Embedding
- Self-Attention
- Causal Mask
- Multi-Head Attention
- Feed Forward Network
- Transformer Block
- GPT Model
- Loss
- Training Loop

### 5.2 完成训练

能够：

- 准备自己的训练数据。
- 将文本转换为训练样本。
- 训练 GPT。
- 观察 Loss。
- 保存模型权重。
- 加载模型。
- 使用模型生成文本。

### 5.3 理解现代大语言模型

能够阅读现代 LLM 相关技术，并理解其基本机制：

- Transformer
- GPT
- Tokenization
- Embedding
- Attention
- Pretraining
- SFT
- RLHF
- DPO
- Inference
- KV Cache
- Quantization
- LoRA

在掌握基础 GPT 后，再进一步学习现代大模型的优化技术。

---

## 6. 学习过程中的代码规范

### 6.1 每个实验单独保存

每个实验都应该独立保存，不要不断修改同一个文件导致无法回顾。

例如：

```text
01-basics/
    01_tensor.py
    02_tensor_shape.py
    03_matrix_operation.py
    04_autograd.py
    05_gradient_descent.py
```

后续：

```text
02-neural-network/
    01_linear_model.py
    02_perceptron.py
    03_neural_network.py
    04_training_loop.py
```

### 6.2 代码应该简单、可读

优先使用容易理解的代码。

不要为了工程化而过度封装。

学习阶段的代码应尽可能让人看清：

- 输入是什么。
- 参数是什么。
- 计算过程是什么。
- 输出是什么。
- 梯度如何产生。
- 参数如何更新。

### 6.3 每个实验需要记录

每个实验尽量记录：

```text
实验名称：

学习目标：

解决的问题：

核心原理：

代码：

运行结果：

结果分析：

我理解了什么：

尚未理解的内容：
```

---

## 7. AI 助手教学规范

任何 AI 助手参与本项目时，都必须遵循以下规则。

### 7.1 不要一次性输出整个 GPT 项目的代码

按照当前学习进度逐步推进。

不要跳过学习步骤，直接给出完整 GPT 实现。

### 7.2 解释代码时，不能只描述代码表面

例如：

```python
loss.backward()
```

不能只解释为：

> 计算梯度。

还需要结合当前学习阶段解释：

- 为什么需要梯度？
- 梯度是针对谁计算的？
- 梯度从哪里产生？
- 梯度如何传递？
- 计算出来的梯度接下来用于什么？
- 参数如何根据梯度更新？

### 7.3 遇到复杂数学概念，先使用直观例子

优先从具体数据、简单数字和实际计算开始。

然后逐步引入：

- 数学表达式。
- 矩阵形式。
- 代码实现。

避免一开始就使用大量抽象符号。

### 7.4 每次学习必须有实际代码

理论学习尽可能配合实验。

代码应当能够在当前电脑运行，并明确：

- 文件名称。
- 文件存放位置。
- 完整代码。
- 执行命令。
- 预期输出。
- 输出结果的解释。

### 7.5 不要默认用户已经理解

即使已经学过某个知识点，也不要认为用户一定完全理解。

如果后续内容依赖之前的概念，应在必要时快速回顾。

特别是以下概念：

- 向量
- 点积
- 矩阵乘法
- 梯度
- 损失函数
- 概率
- 神经网络
- 反向传播

### 7.6 每一步完成后再继续

每次只安排适量任务。

当需要用户操作电脑时：

1. 提供具体命令。
2. 告诉用户在哪里执行。
3. 说明预期结果。
4. 等待用户反馈。
5. 根据真实反馈继续。

不要默认用户已经完成了尚未执行的步骤。

如果用户遇到错误，先解决当前错误，不要直接跳到后续内容。

---

## 8. 当前学习进度

### 已完成

#### 基础环境

- [x] Windows 11 环境确认。
- [x] 确认 CPU：Intel Core i7-12700。
- [x] 确认内存：32 GB。
- [x] 确认无独立 NVIDIA GPU。
- [x] 确认使用 CPU 训练。
- [x] Python 项目虚拟环境创建成功。
- [x] Python 3.12 虚拟环境确认。
- [x] PyTorch 安装成功。
- [x] PyTorch 版本：2.15.0。

项目目录：

```text
E:\Work\my-gpt
```

虚拟环境：

```text
E:\Work\my-gpt\.venv
```

当前终端：

```text
(.venv) E:\Work\my-gpt>
```

已执行：

```bash
pip install torch
```

安装成功。

### 已完成（续）

- [x] 验证 PyTorch 能否正常导入（Python 3.12.10 / PyTorch 2.15.0+cpu / CUDA=False）。
- [x] 验证 Tensor 运算（`torch.tensor([1,2,3])` 正常输出）。
- [x] 验证当前 CPU 运行环境。
- [x] 编写第一个 PyTorch 实验：`01_gradient.py`。
- [x] 完成第一个梯度实验：输出 `gradient = 7.0`（函数 `y = x² + 3x + 1` 的导数为 `2x + 3`）。
- [x] 完成 Tensor 基础与形状实验：`01-basics/01_tensor.py`（标量/向量/矩阵、shape、ndim、dtype、逐元素运算）。
- [x] 完成向量点积实验：`01-basics/02_dot_product.py`（手动点积、`torch.dot`、方向关系）。
- [x] 完成矩阵乘法实验：`01-basics/03_matrix_multiply.py`。
- [x] 阶段一完成：`03-bigram/` 字符级 Bigram 神经语言模型（词表、编码、batch、训练、生成、5 组对照实验）。
- [x] 阶段二完成：`04-char-gpt/` 字符级 GPT（字符级 Tokenizer、Token/Position Embedding、因果多头自注意力、Transformer Block、训练循环、temperature / top-k / top-p 生成、4 组对照实验）。
- [x] 完成"背书检测"：`04-char-gpt/probe.py`，用 8 字片段命中率 + 接缝是否在原文中，区分"检索"和"逐字预测"。
- [x] 完成《西游记》语料规模实验：`04-char-gpt/prepare_xiyouji.py` + `corpus_scale.py`，1 KB / 10 KB / 100 KB / 72 万字四档 + 100 KB×6000 步控制组，结论见 `README.md` §10。
- [x] 阶段三完成：`05-attention/` 手算 Self-Attention（`attention_by_hand.py`，4 字 4 维，与 `CausalSelfAttention` 对拍误差 0）。
- [x] 打开真实模型的 16 个注意力头：`05-attention/inspect_heads.py`（统计表 + ASCII 热力图 + 逐行 argmax）。
- [x] 删头实验：`05-attention/head_ablation.py`，证明"注意力集中 ≠ 重要"（最专注的头排 11/16）。

### 尚未完成

- [ ] 实现 BPE Tokenizer。
- [ ] 理解 KV cache / 推理优化。
- [ ] 预训练 → SFT → 对齐的完整理解。

---

## 9. 当前下一步任务

### 当前任务：从 Attention 走向推理与分词

阶段三（`05-attention/`）已经把注意力的每个数字算完，也看清了 16 个头的行为：

- 手算与模型对拍误差 `0`；
- L3H2 是"锚点头"（冒号出现在哪就盯哪），但删掉它 loss 只涨 0.0069；
- 最重要的头是第一层的 L0H2（"看前一个字"，+0.0562）；
- 每层平均熵 0.891 → 0.819 → 0.772 → 0.607，越深越挑剔。

下一步两个方向，二选一（建议先做 1）：

1. **KV cache**：`generate()` 现在每个字符重跑整段前向。把每层的 K、V 缓存下来，
   生成 100 个字从 100 次前向变成 1 次前向 + 100 次增量计算，实测加速比。
2. **BPE Tokenizer**：把词表从 4,413 个字符压到几千个子词，重跑语料规模实验，
   看"背书临界点"会不会移动。

---

## 10. 第一个实验：理解梯度（已完成）

实际文件（与最初规划路径不同）：

```text
01_gradient.py
```

代码：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)

y = x ** 2 + 3 * x + 1

y.backward()

print("x =", x.item())
print("y =", y.item())
print("gradient =", x.grad.item())
```

预期结果：

```text
x = 2.0
y = 11.0
gradient = 7.0
```

学习目标：

- 理解 Tensor。
- 理解 `requires_grad`。
- 理解计算图。
- 理解 `backward()`。
- 理解 `grad`。
- 理解模型训练为什么需要梯度。

暂时不要跳过这个实验。

---

## 11. 训练资源限制与实验策略

本项目所有训练实验都需要考虑当前硬件：

```text
CPU: Intel i7-12700
RAM: 32 GB
GPU: None
```

因此：

- 使用小规模数据集。
- 使用较小的模型。
- 优先选择 CPU 可完成的实验。
- 不使用 CUDA 专属代码。
- 不要求安装 NVIDIA CUDA。
- 不追求大规模训练。
- 训练耗时较长时，先减少模型规模。
- 避免一次性加载过大的数据集。
- 避免生成过大的模型权重。
- 训练代码应尽可能支持断点保存。

可以训练：

- 简单神经网络。
- MNIST 模型。
- 字符级语言模型。
- 小型 Transformer。
- 小型 GPT。

无法通过当前硬件在合理时间内完成现代大型 GPT 的完整预训练。真正的大模型训练属于后续理论和工程研究，不是本项目的本地训练目标。

---

## 12. 项目最终学习顺序

严格按照以下顺序逐步推进：

```text
阶段 1：PyTorch 环境验证
    ↓
阶段 2：Tensor
    ↓
阶段 3：Tensor Shape 与维度
    ↓
阶段 4：向量运算和矩阵运算
    ↓
阶段 5：自动求导
    ↓
阶段 6：梯度
    ↓
阶段 7：梯度下降
    ↓
阶段 8：损失函数
    ↓
阶段 9：训练一个简单模型
    ↓
阶段 10：神经网络
    ↓
阶段 11：语言模型
    ↓
阶段 12：字符级预测
    ↓
阶段 13：Tokenizer
    ↓
阶段 14：Embedding
    ↓
阶段 15：Positional Encoding
    ↓
阶段 16：Attention
    ↓
阶段 17：Self-Attention
    ↓
阶段 18：Causal Attention
    ↓
阶段 19：Multi-Head Attention
    ↓
阶段 20：Transformer Block
    ↓
阶段 21：GPT Architecture
    ↓
阶段 22：GPT Training
    ↓
阶段 23：Text Generation
    ↓
阶段 24：预训练
    ↓
阶段 25：SFT
    ↓
阶段 26：偏好对齐
    ↓
阶段 27：理解现代 LLM
```

实际学习过程中，阶段可以根据理解情况拆分得更细，不得为了赶进度跳过基础知识。

---

## 13. 项目完成标准

当项目完成时，我应当能够：

1. 解释大语言模型的基本工作原理。
2. 解释 GPT 如何预测下一个 Token。
3. 解释文本如何转换为 Token ID。
4. 解释 Embedding 的作用。
5. 解释 Attention 的数学计算。
6. 自己实现 Self-Attention。
7. 自己实现 Transformer Block。
8. 自己实现 GPT。
9. 编写训练循环。
10. 使用训练数据训练模型。
11. 观察和分析训练 Loss。
12. 保存和加载模型。
13. 使用训练后的模型生成文本。
14. 理解预训练和微调的区别。
15. 能够阅读主流大语言模型的基础实现。

---

## 14. 当前状态总结

环境搭建、PyTorch 基础、Bigram 语言模型（阶段一）、字符级 GPT（阶段二）均已完成。
`04-char-gpt/` 可以完整训练一个 4 层、约 84 万参数的 Transformer，并在 CPU 上生成文本。
已经用《西游记》72 万字验证了"记忆 → 学规律"的临界点（参数/字符比 948:1 时完整复述，
2.7:1 时不再复述、开始自己造句）。阶段三已把 Self-Attention 手算完、把 16 个头打开，
当前进入"推理优化与分词"阶段。

当前进度：

```text
环境搭建                 ██████████ 100%

PyTorch 与数学基础        ██████████ 100%

字符级 Bigram（阶段一）   ██████████ 100%

字符级 GPT（阶段二）      ██████████ 100%

语料规模 / 记忆机制实验   ██████████ 100%

Attention 逐数值理解      ██████████ 100%（手算对拍误差 0，16 个头已分析）

注意力头的重要性实验      ██████████ 100%（删头测 loss，误差量级 1e-2）

KV cache / 推理优化       ░░░░░░░░░░   0%

BPE Tokenizer            ░░░░░░░░░░   0%

预训练 / SFT / 对齐       ░░░░░░░░░░   0%
```

当前唯一下一步：

**给 `generate()` 加 KV cache，实测生成 100 个字的加速比。**

---

## 15. 给 AI 助手的启动指令

当 AI 助手读取本文件时：

1. 先阅读本文件，了解项目目标、学习路线、硬件环境和当前进度。
2. 不要重新规划整个学习路线，除非发现确实存在明显问题。
3. 不要重复已经完成的环境安装步骤。
4. 从“当前下一步任务”继续推进。
5. 当前下一步是"给 generate() 加 KV cache"；PyTorch 基础、Bigram（`03-bigram/`）、字符级 GPT（`04-char-gpt/`）、Attention 手算与头分析（`05-attention/`）均已完成，不要重复。
6. 用户是通过逐步学习的方式掌握 AI/ML，部分数学概念需要使用简单实例反复解释。
7. 每次讲解应当由浅入深，配合实际代码、运行结果和原理解释。
8. 以中文进行教学。
9. 不要一次性输出后续所有代码。
10. 每次完成一个学习单元后，再安排下一单元。
11. 如果用户的理解出现困难，停留在当前知识点，换一种解释方式，不要强行推进。
12. 以最终亲手实现一个小型 GPT 为核心目标。

---

**项目的核心理念：不是使用 AI，而是理解 AI 是如何被构建出来的。**
