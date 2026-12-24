# 从神经网络到大语言模型：为什么预测下一个词，就能学会语言？

> 上篇：[从感知器到神经网络：为什么多个简单计算单元组合起来，就能解决 XOR 问题？](neural-network.md)

## 一、一个看起来很简单的问题

假设给你一句话：

> 今天天气非常……

你可能会想到：

- 好
- 糟糕
- 炎热
- 寒冷

为什么你能够预测后面的内容？

因为你在生活中接触过大量语言，逐渐掌握了词语之间的关系。

例如：

- 天气非常好。
- 天气非常糟糕。
- 天气非常炎热。
- 天气非常寒冷。

当你看到前面的文字时，大脑会根据已有的语言经验，判断后面出现什么内容的可能性更高。

那么，我们能不能让计算机也做同样的事情？

例如，让计算机看到：

```text
今天天气非常
```

然后预测：

```text
好
```

如果计算机能够从大量文本中学习这种预测能力，它就有可能逐渐掌握语言中的规律。

这就是大语言模型最核心的训练思想：

**根据前面的内容，预测下一个 Token。**

## 二、为什么预测下一个词，就能学习语言？

我们先看一个简单的例子。

假设训练数据中有以下句子：

```text
我喜欢学习机器学习。
我喜欢学习人工智能。
我喜欢学习编程。
```

我们可以把它拆成很多训练样本：

| 输入 | 预测目标 |
|---|---|
| 我 | 喜欢 |
| 我喜欢 | 学习 |
| 我喜欢学习 | 机器 |
| 我喜欢学习机器 | 学习 |
| 我喜欢学习机器学习 | 。 |

每一行都在训练模型完成同一个任务：

根据前面的文字，预测下一个 Token。

随着训练样本不断增加，模型会逐渐发现：

- 我后面经常出现喜欢。
- 喜欢后面经常出现学习。
- 学习后面可能出现机器学习、人工智能、编程。
- 不同的上下文会影响下一个 Token 的选择。

模型并没有被直接告知什么是主语、谓语、语法或语义。

它只是不断学习预测下一个 Token 所需要的统计规律。

但这里有一个非常重要的现象：

**想要准确预测下一个 Token，模型必须从上下文中提取越来越多的信息。**

例如：

```text
苹果很好吃。
苹果公司的产品很好用。
```

同样是苹果，在不同上下文中，它可能代表水果，也可能代表公司。

如果模型只记住单词本身，而不理解它周围的上下文，就很难准确预测后续内容。

因此，语言模型需要一种能力：

根据上下文理解当前 Token 的含义。

这就引出了 Embedding 和 Attention。

## 三、第一步：计算机如何理解文字？

神经网络本质上是数学计算。

它接收的是数字，而不是人类能够直接阅读的文字。

例如：

```text
我喜欢人工智能
```

计算机不能直接把这句话放进矩阵乘法中。

我们需要先把文字转换成数字。

### 1. Tokenization：把文字拆分成 Token

首先，需要一个分词或 Token 化过程。

例如：

```text
我喜欢人工智能
```

可以拆成：

```text
我 | 喜欢 | 人工 | 智能
```

注意，实际 GPT 使用的 Tokenizer 不一定按照汉语词语拆分，一个 Token 可能是一个汉字、词语的一部分、完整词语或其他文本片段。

每个 Token 都有一个唯一的整数 ID：

```text
我       → 101
喜欢     → 205
人工     → 306
智能     → 407
```

这里的数字只是示意。

现在，文字就变成了数字序列：

```python
[101, 205, 306, 407]
```

但这还不够。

### 2. 为什么不能直接使用 Token ID？

假设：

```text
苹果 → 100
香蕉 → 200
汽车 → 300
```

这些数字只是编号。

100 并不意味着苹果比香蕉少，也不意味着苹果和香蕉之间存在某种数学距离。

Token ID 本质上只是索引。

如果直接使用这些整数进行计算，模型可能会错误地把编号大小当成有意义的特征。

所以，我们需要把每个 Token ID 转换成一个向量。

这就是 Embedding。

### 3. Embedding：把 Token 转换成向量

假设我们使用 4 维向量表示每个 Token：

```text
苹果 → [0.2, 0.8, 0.1, 0.5]
香蕉 → [0.3, 0.7, 0.2, 0.4]
汽车 → [0.9, 0.1, 0.8, 0.2]
```

这些向量中的数字不是人为指定的语义标签，而是模型通过训练学习出来的参数。

我们可以把 Embedding 理解为：

**把离散的 Token ID 映射到连续的向量空间，让神经网络能够对文字进行数学运算。**

例如：

```text
Token ID
   │
   ▼
Embedding 层
   │
   ▼
[0.2, 0.8, 0.1, 0.5]
   │
   ▼
神经网络
```

随着训练进行，Embedding 会逐渐形成有用的表示。

语义或使用方式相似的 Token，在某些表示空间中可能呈现出相似关系。

## 四、第二步：为什么需要 Attention？

现在我们已经能够把文字转换成向量。

但是还有一个问题。

假设有一句话：

```text
小明把苹果放进冰箱，因为它需要保鲜。
```

这里的“它”指什么？

我们需要结合前面的上下文才能理解。

如果模型只看当前 Token，就无法充分利用前面的信息。

那么，能不能让模型在处理一个 Token 时，同时参考前面其他 Token？

这就是 Attention（注意力机制）要解决的问题。

### 1. Attention 的直觉

假设输入：

```text
小明 喜欢 苹果
```

当模型处理“喜欢”时，它可能需要关注：

- 小明：谁喜欢？
- 苹果：喜欢什么？

不同位置的 Token，对当前计算的重要程度不同。

Attention 就是让模型根据当前上下文，动态计算不同 Token 之间的关联程度。

### 2. Query、Key、Value 是什么？

Attention 中有三个重要概念：

- Query（Q）：当前 Token 想寻找什么信息。
- Key（K）：每个 Token 提供什么特征用于匹配。
- Value（V）：每个 Token 实际提供的信息内容。

可以用一个简单的比喻：

假设你在图书馆找一本书。

- Query：你想找什么。
- Key：每本书的索引信息。
- Value：书本真正的内容。

模型会比较 Query 和各个 Key，计算相关程度，再根据相关程度对 Value 加权求和。

数学公式：

$$
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

我们逐步理解：

第一步，计算 Q 和 K 的相似程度：

$$
QK^T
$$

第二步，除以 $\sqrt{d_k}$，控制数值范围。

第三步，通过 Softmax 转换成权重：

$$
softmax(\cdot)
$$

第四步，根据权重组合 V：

$$
Attention=权重\times V
$$

最终得到融合上下文信息的新表示。

### 3. 为什么叫注意力？

因为模型不再平均对待所有 Token。

它会根据当前上下文，动态决定应该从哪些位置获取更多信息。

例如：

```text
小明把苹果放进冰箱，因为它需要保鲜。
```

在处理“它”时，模型可以关注前面的“苹果”。

当然，实际模型中的注意力并不是简单的人类指代判断，而是通过训练学习各种上下文关联。

## 五、第三步：Transformer 是什么？

现在，我们已经有了两个重要组件：

1. Embedding：把 Token 转换成向量。
2. Attention：让不同 Token 之间交换上下文信息。

那么，如何把它们组织成一个完整的语言模型？

这就引出了 Transformer。

Transformer 是一种基于注意力机制的神经网络架构。

GPT 使用的是 Transformer 的 Decoder-only 架构。

一个简化的 GPT 结构：

```text
             输入文本
                │
                ▼
            Tokenizer
                │
                ▼
             Token ID
                │
                ▼
            Embedding
                │
                ▼
          Positional Encoding
                │
                ▼
          Transformer Block
                │
          ┌─────┴─────┐
          │           │
       Attention    Feed Forward
          │           │
          └─────┬─────┘
                │
          多层重复堆叠
                │
                ▼
           Linear Layer
                │
                ▼
              Softmax
                │
                ▼
        下一个 Token 的概率
```

这里有几个值得注意的地方。

### 1. 位置编码

如果只有 Embedding，模型得到的是 Token 的向量。

但是语言有顺序。

例如：

```text
狗咬人
人咬狗
```

文字完全相同，只是顺序不同，含义却发生了变化。

因此，模型需要知道每个 Token 所处的位置。

GPT 类模型通常使用 RoPE（旋转位置编码）等方式，将位置信息融入注意力计算。

### 2. Transformer Block

一个典型的 Transformer Block 主要包含：

- Masked Self-Attention
- Feed Forward Network
- 残差连接
- Layer Normalization

其中：

Attention 负责让 Token 之间交换信息。

Feed Forward 负责对每个位置的表示进一步进行非线性变换。

残差连接和归一化则帮助深层网络稳定训练。

### 3. 为什么需要 Masked Attention？

GPT 是自回归语言模型。

预测当前位置的 Token 时，只允许使用当前位置及之前的内容，不能偷看未来。

例如：

```text
我 喜欢 学习 人工 智能
```

当预测“学习”后面的内容时，模型不能提前看到“人工智能”。

因此需要使用 Causal Mask（因果掩码）。

它保证模型只能关注当前位置之前的 Token。

这让训练过程符合实际生成过程。

## 六、第四步：语言模型究竟如何训练？

现在，我们已经有了完整的网络结构。

接下来就是训练。

假设训练文本：

```text
我喜欢学习人工智能
```

经过 Tokenizer 之后：

```text
[我, 喜欢, 学习, 人工, 智能]
```

我们构造输入和目标：

| 输入 | 目标 |
|---|---|
| 我 | 喜欢 |
| 我 喜欢 | 学习 |
| 我 喜欢 学习 | 人工 |
| 我 喜欢 学习 人工 | 智能 |

模型需要完成以下工作：

1. 输入前面的 Token。
2. 经过 Embedding。
3. 经过 Transformer。
4. 输出下一个 Token 的概率分布。
5. 与真实的下一个 Token 比较。
6. 计算损失。
7. 通过反向传播更新参数。

例如：

真实下一个 Token 是“喜欢”。

模型预测：

| Token | 概率 |
|---|---:|
| 喜欢 | 0.70 |
| 学习 | 0.15 |
| 编程 | 0.10 |
| 其他 | 0.05 |

这次预测比较准确。

如果模型给“喜欢”的概率只有 0.01，那么损失就会比较大。

语言模型通常使用交叉熵损失：

$$
L=-\log P(y_{true})
$$

其中：

$P(y_{true})$ 表示模型分配给真实 Token 的概率。

真实 Token 的概率越高，损失越小。

通过大量训练样本，模型不断调整参数，让正确 Token 的概率越来越高。

这就是大语言模型预训练的基本过程。

## 七、动手实践：用 PyTorch 训练一个极简语言模型

理论已经讲得差不多了。

现在，我们不依赖 Spring AI、Transformers 或其他高级框架，直接使用 PyTorch 实现一个极简字符级语言模型。

这个实验的目的不是训练出真正的 GPT，而是亲眼观察：

**神经网络如何通过预测下一个字符，逐渐学会一段文本的规律。**

### 1. 准备训练语料

先准备一段简单的文本：

```python
text = """
我喜欢学习人工智能。
我喜欢学习机器学习。
机器学习是人工智能的一个重要领域。
神经网络是机器学习的一种方法。
深度学习使用多层神经网络。
人工智能正在改变世界。
"""
```

为了方便理解，我们暂时不使用复杂的 Tokenizer，而是直接使用字符作为 Token。

### 2. 构建字符词表

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

text = """
我喜欢学习人工智能。
我喜欢学习机器学习。
机器学习是人工智能的一个重要领域。
神经网络是机器学习的一种方法。
深度学习使用多层神经网络。
人工智能正在改变世界。
"""

# 建立字符词表
chars = sorted(set(text))

vocab_size = len(chars)

# 字符与数字之间的映射
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

# 编码和解码
def encode(s):
    return [stoi[ch] for ch in s]

def decode(ids):
    return ''.join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)

print("词表大小:", vocab_size)
print("编码结果:", data)
```

现在，每个字符都对应一个整数 ID。

### 3. 构建训练数据

我们希望模型根据前面的字符预测下一个字符。

例如：

```text
输入：我
目标：喜

输入：我喜
目标：欢

输入：我喜欢
目标：学
```

代码：

```python
block_size = 8

def get_batch():
    # 随机选择一个起始位置
    ix = torch.randint(
        len(data) - block_size,
        (16,)
    )

    # 输入序列
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    # 目标序列：向后移动一个位置
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y
```

这里有一个非常重要的细节：

输入和目标只相差一个字符。

这就是自回归语言模型的训练方式。

### 4. 构建一个最简单的语言模型

先不实现 Transformer。

我们使用 Embedding、GRU 和 Linear 构建一个小型语言模型。

GRU 是一种循环神经网络结构，能够处理序列信息。

```python
class LanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # 字符 ID 转换为向量
        self.embedding = nn.Embedding(
            vocab_size, 32
        )

        # 处理序列信息
        self.rnn = nn.GRU(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        # 输出每个字符的预测分数
        self.linear = nn.Linear(
            64, vocab_size
        )

    def forward(self, x):
        x = self.embedding(x)

        x, _ = self.rnn(x)

        logits = self.linear(x)

        return logits


model = LanguageModel(vocab_size)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
```

整个模型的结构：

```text
字符 ID
   │
   ▼
Embedding
   │
   ▼
GRU
   │
   ▼
Linear
   │
   ▼
下一个字符的预测分数
```

### 5. 开始训练

```python
for step in range(3000):

    x, y = get_batch()

    # 前向传播
    logits = model(x)

    # 计算交叉熵损失
    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    # 梯度清零
    optimizer.zero_grad()

    # 反向传播
    loss.backward()

    # 更新参数
    optimizer.step()

    if step % 500 == 0:
        print(
            f"Step: {step}, Loss: {loss.item():.4f}"
        )
```

观察训练过程中的 Loss。

如果训练正常，你会看到损失整体逐渐下降。

这说明模型正在学习训练语料中的字符序列规律。

### 6. 让模型生成文本

训练完成之后，我们可以让模型根据一个起始字符继续生成。

```python
@torch.no_grad()
def generate(start, max_new_tokens=100):

    model.eval()

    # 起始文本编码
    ids = torch.tensor(
        [encode(start)],
        dtype=torch.long
    )

    for _ in range(max_new_tokens):

        # 获取最后一个位置的预测
        logits = model(ids)

        logits = logits[:, -1, :]

        # 转换为概率
        probs = F.softmax(logits, dim=-1)

        # 按概率采样下一个字符
        next_id = torch.multinomial(
            probs, num_samples=1
        )

        # 拼接到原序列
        ids = torch.cat(
            [ids, next_id],
            dim=1
        )

    model.train()

    return decode(ids[0].tolist())


print(generate("我喜欢"))
```

你可能会发现，生成的内容有时很像训练文本，有时会出现不太合理的组合。

这是正常的。

因为我们的语料非常少，模型也非常简单。

它只能学习到有限的字符组合规律。

但最重要的是，我们已经亲自完成了一个语言模型：

- 把文字转换成 Token ID。
- 使用 Embedding 转换成向量。
- 使用神经网络处理序列。
- 预测下一个 Token。
- 使用交叉熵计算损失。
- 使用反向传播更新参数。
- 根据概率生成新的文本。

这就是语言模型最基础的工作流程。

## 八、那么，为什么这个模型还不是 GPT？

我们刚才使用的是 GRU，而 GPT 使用的是 Transformer。

两者都可以完成下一个 Token 预测任务，但处理上下文的方式不同。

GRU 通过循环结构，逐步处理序列。

Transformer 则使用 Attention，让不同位置的 Token 直接建立上下文关联。

此外，真正的 GPT 还包含：

1. 更大规模的 Tokenizer 和词表。
2. 更高维度的 Embedding。
3. 多头注意力机制（Multi-Head Attention）。
4. 多层 Transformer Block。
5. 因果掩码（Causal Mask）。
6. 大规模高质量训练语料。
7. 大规模参数和分布式训练。

我们刚才实现的模型只是一个教学实验，但它已经包含了语言模型最重要的训练目标。

## 九、总结：GPT 的核心思想是什么？

回顾整个学习过程：

最开始，我们学习线性回归，让机器学习数值之间的关系。

接着，我们学习感知器，让机器学会分类。

然后，我们通过多个感知器组合，理解了神经网络如何获得更复杂的表达能力。

现在，我们进一步发现：

如果把文本转换成 Token，让神经网络学习根据前面的 Token 预测下一个 Token，就可以训练出语言模型。

整个过程可以总结为：

$$
文本\rightarrow Token
$$

$$
Token\rightarrow Embedding
$$

$$
Embedding\rightarrow Transformer
$$

$$
Transformer\rightarrow 下一个Token的概率
$$

$$
预测结果\rightarrow 损失函数
$$

$$
损失函数\rightarrow 反向传播
$$

$$
反向传播\rightarrow 参数更新
$$

不断重复这个过程，模型就能从大量文本中学习语言规律。

**GPT 并不是通过程序员提前编写大量语言规则来理解语言，而是通过神经网络，从海量文本中学习如何预测下一个 Token。**

这就是大语言模型最核心的思想。

而我们接下来要研究的问题是：

如果预测下一个 Token 就是训练目标，那么模型究竟是如何通过这个简单任务，逐渐获得上下文理解、知识组织、推理和代码生成能力的？

这才是大语言模型最值得深入研究的地方。
