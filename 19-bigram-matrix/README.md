# 19-bigram-matrix — 只有一个矩阵 W 的语言模型（V1）

> 今天只解决一个问题：**不用 GPT、不用 Attention、不用 Embedding，能不能训练一个模型预测下一个字？**
> 答案：能。只需要一个 $7 \times 7$ 的矩阵 $W$（49 个参数），外加一次 softmax 和一个交叉熵损失。
> **V1 目标**：把模型训练好并保存成文件，让另一个脚本可以独立加载、预测。

## 1. 确定训练语料

只使用一句话：`我喜欢机器学习`。每个汉字看成一个 Token（暂不用 UTF-8 字节编码）。

| Token | 我 | 喜 | 欢 | 机 | 器 | 学 | 习 |
|---|---|---|---|---|---|---|---|
| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |

> 注：代码里用 `vocab = sorted(set(text))` 建词表，按 Unicode 排序后顺序是 `习 喜 器 学 我 机 欢`，编号 0~6 是这 7 个字，不影响训练。

## 2. 构造训练数据

答案就在原文本的下一个位置（自监督学习），不需要人工标注：

```python
x = [0, 1, 2, 3, 4, 5]      # 我 喜 欢 机 器 学
y = [1, 2, 3, 4, 5, 6]      # 喜 欢 机 器 学 习
```

对应关系：`我 → 喜 → 欢 → 机 → 器 → 学 → 习`。模型只根据当前一个字符预测下一个字符。

## 3. 模型：一个线性层 = 一个矩阵

$$W \in \mathbb{R}^{7 \times 7}$$

$$scores = xW,\qquad P(y \mid x) = \text{Softmax}(xW)$$

- `nn.Linear(7, 7, bias=False)` 就是矩阵 $W$，没有偏置。
- `forward` 里先把 Token ID 用 `nn.functional.one_hot` 变成 7 维 one-hot 向量，再乘 $W$。
- one-hot 乘矩阵 = 取矩阵的一行：`one_hot(2) @ W == W[2]`。
- 参数总量：$7 \times 7 = 49$ 个数字。

## 4. 代码

目录下两个文件：

- `train.py`：建词表 → 构造 `x, y` → 训练 1000 步（AdamW，lr=0.05）→ 保存 `tiny-model.pt`
- `predict.py`：重新定义 `TinyModel` → 加载 `tiny-model.pt` → 对每个字预测下一个字

运行命令（在 `19-bigram-matrix` 目录下）：

```cmd
..\.venv\Scripts\python.exe train.py
..\.venv\Scripts\python.exe predict.py
```

`train.py` 核心部分：

```python
class TinyModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.W = nn.Linear(vocab_size, vocab_size, bias=False)

    def forward(self, x):
        x = nn.functional.one_hot(x, num_classes=self.W.in_features).float()
        return self.W(x)

model = TinyModel(len(vocab))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

for step in range(1000):
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"step={step}, loss={loss.item():.4f}")

torch.save({"model": model.state_dict(), "vocab": vocab}, "tiny-model.pt")
```

保存的 `tiny-model.pt` 里只有两样东西：**模型参数（`state_dict`）和词表 `vocab`**。

## 5. 实测输出

```text
step=0, loss=2.0294
step=100, loss=0.0479
step=200, loss=0.0205
step=300, loss=0.0129
step=400, loss=0.0094
step=500, loss=0.0075
step=600, loss=0.0063
step=700, loss=0.0055
step=800, loss=0.0048
step=900, loss=0.0044
模型训练完成！
```

`predict.py`：

```text
习 -> 机
喜 -> 欢
器 -> 学
学 -> 习
我 -> 喜
机 -> 器
```

全部 7 个字的预测概率（另跑一次性核对）：

| 输入 | 预测 | 最大概率 |
|---|---|---|
| 我 | 喜 | 0.9964 |
| 喜 | 欢 | 0.9959 |
| 欢 | 机 | 0.9961 |
| 机 | 器 | 0.9960 |
| 器 | 学 | 0.9959 |
| 学 | 习 | 0.9960 |
| 习 | 机 | 0.1688 |

## 6. 结果分析

1. **Loss 从 2.03 降到 0.0044**（随机乱猜约为 $\ln 7 \approx 1.946$），49 个参数就把这条规律学透了。
2. **W 自己长成了查找表**：6 个训练过的行，各自把目标字推到概率 0.996，其余接近 0。
3. **「习」的预测是随机的**：`习 -> 机` 概率只有 0.1688（接近 $1/7 \approx 0.143$）。
   因为训练样本里「习」只出现在答案 `y`，从没出现在输入 `x`，`W` 的第 0 行（sorted 后「习」是 0 号）一次都没参与训练，梯度恒为 0，保持随机初始化的值。没固定随机种子，所以每次运行「习 -> ?」都可能不同。
4. **`predict.py` 的循环 `for ch in vocab[:-1]` 跳过了最后一个字**。sorted 词表最后一个是「欢」，所以打印列表里没有 `欢 -> 机`；实际模型对「欢」的预测是正确的（概率 0.9961），把循环改成 `for ch in vocab:` 就能打印出来。

## 7. V1 的局限

语料换成两句：

```text
我喜欢机器学习
我喜欢人工智能
```

看到「我喜欢」时，下一个字可能是「机」，也可能是「人」。
模型只看**最后一个字**「欢」，无法区分这两种情况，W 的「欢」行只能给出一个折中的概率分布。

所以下一步：**让神经网络同时看到前面多个字符，而不是只看当前一个字符** —— 这就是上下文建模，也是 GPT 的起点。

## 8. 记住三件事

1. GPT 本质上是在做下一个 Token 预测。
2. 训练数据可以从普通文本自动构造（答案就在下一个位置）。
3. 模型通过降低交叉熵 Loss，不断调整自己的参数。
