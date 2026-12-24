# 01_logistic_regression.py 代码逐段解读

> 对应代码：`01_logistic_regression.py`（多分类逻辑回归 / Softmax Regression，784 → 10，7,850 个参数）
> 整理日期：2026-12-25
>
> **⭐ 本文重点：第八节「这段代码最值得思考的问题：为什么这么简单的模型就能识别数字？」**
> 前面的二～七节是铺垫（多分类怎么来、代码每一行在做什么），第八节回答「它凭什么能认出数字、又为什么不够用」。

---

这段代码非常值得认真学习，因为它完成了一个重要的过渡：

**从我们之前学习的逻辑回归，走向真正的神经网络和深度学习。**

而且有一个很有意思的地方：这段代码虽然使用了 PyTorch，但它实际上还没有使用隐藏层，也没有使用我们通常理解的深度神经网络。

它做的事情是：

> 把一张手写数字图片转换成 784 个数字，然后使用一个线性模型，同时判断它属于 0～9 中的哪一个数字。

我们按照你喜欢的学习方式来理解：先理解问题，再理解数学原理，最后回到代码。

## 一、先理解：我们要解决什么问题？

MNIST 是一个手写数字识别数据集。

每张图片：

- 宽度：28 像素
- 高度：28 像素
- 灰度：每个像素的值是 0～255
- 标签：0～9 中的一个数字

假设我们有这样一张图片，计算机看到的不是数字 7，而是一个矩阵：

$$
X = \begin{bmatrix}
0 & 0 & 0 & \cdots & 0 \\
0 & 0 & 25 & \cdots & 0 \\
0 & 30 & 180 & \cdots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots
\end{bmatrix}
$$

这个矩阵有：

$$
28 \times 28 = 784
$$

个数字。

我们的任务是：

**根据这 784 个数字，判断图片属于哪个类别。**

这里就产生了一个问题：

以前学习的逻辑回归，通常解决的是二分类问题。例如：

- 是否是猫？
- 是否是狗？

现在我们有 10 个类别：

- 是数字 0？
- 是数字 1？
- 是数字 2？
- ……
- 是数字 9？

这就需要引入多分类逻辑回归（Softmax Regression）。

## 二、从二分类逻辑回归过渡到多分类

先回忆一下我们之前学过的逻辑回归。

假设输入是一个向量：

$$
X = [x_1, x_2, \ldots, x_{784}]
$$

逻辑回归先进行线性计算：

$$
z = w_1 x_1 + w_2 x_2 + \cdots + w_{784} x_{784} + b
$$

然后通过 Sigmoid 函数：

$$
P(y=1) = \frac{1}{1 + e^{-z}}
$$

得到一个 0～1 之间的概率。

但是现在有 10 个类别，一个概率显然不够。怎么办？

**我们可以同时建立 10 个线性计算器，每个计算器负责一个数字。**

```
输入：784 个像素特征
        │
        ▼
线性计算：784 → 10（同时输出 10 个得分）
        │
        ├── 0 得分
        ├── 1 得分
        ├── 2 得分
        ├── 3 得分
        ├── 4 得分
        ├── 5 得分
        ├── 6 得分
        ├── 7 得分
        ├── 8 得分
        └── 9 得分
        │
        ▼
Softmax → 10 个类别的概率
0：0.01，1：0.02，2：0.03，3：0.01，4：0.02
5：0.01，6：0.02，7：0.85，8：0.02，9：0.01
        │
        ▼
预测结果：7
```

这就是多分类逻辑回归的基本思想。

### 1. 数学上发生了什么？

以前只有一个输出：

$$
z = w^T x + b
$$

现在变成了 10 个输出：

$$
Z = WX + b
$$

其中：

- $X$：784 维输入向量
- $W$：10 × 784 的权重矩阵
- $b$：10 维偏置向量
- $Z$：10 维输出向量

例如：

$$
Z = \begin{bmatrix}
1.2 \\ 0.5 \\ -0.8 \\ 0.2 \\ 1.5 \\ -0.3 \\ 0.8 \\ 4.5 \\ 0.1 \\ -0.5
\end{bmatrix}
$$

注意，这里的数字不是概率，而是模型计算出来的得分（Logits）。

### 2. 为什么需要 Softmax？

我们希望把这 10 个得分转换成概率。Softmax 公式：

$$
P(y=i) = \frac{e^{z_i}}{\sum_{j=0}^{9} e^{z_j}}
$$

它有两个重要特点：

1. 每个概率都在 0～1 之间。
2. 所有类别的概率加起来等于 1。

例如：

| 数字 | 模型得分 | Softmax 概率 |
| --- | --- | --- |
| 0 | 1.2 | 0.03 |
| 1 | 0.5 | 0.02 |
| 2 | -0.8 | 0.01 |
| 3 | 0.2 | 0.02 |
| 4 | 1.5 | 0.04 |
| 5 | -0.3 | 0.01 |
| 6 | 0.8 | 0.02 |
| 7 | 4.5 | 0.82 |
| 8 | 0.1 | 0.02 |
| 9 | -0.5 | 0.01 |

这里 7 的概率最高，因此预测为 7。这就是 Softmax Regression。

## 三、理解代码：数据准备

现在回到你的代码。

```python
df = pd.read_csv(DATA_PATH)

labels = df.iloc[:, 0].values.astype("int64")

pixels = df.iloc[:, 1:].values.astype("float32") / 255.0

X = torch.from_numpy(pixels)
y = torch.from_numpy(labels)
```

首先看一下数据结构。MNIST 的 CSV 文件大概是这样的：

| label | pixel0 | pixel1 | pixel2 | ... |
| --- | --- | --- | --- | --- |
| 7 | 0 | 0 | 0 | ... |
| 2 | 0 | 0 | 0 | ... |
| 1 | 0 | 0 | 0 | ... |
| 0 | 0 | 0 | 0 | ... |

第一列是标签，后面 784 列是像素。因此：

```python
labels = df.iloc[:, 0]   # 提取正确答案
pixels = df.iloc[:, 1:]  # 提取图片数据
```

### 为什么除以 255？

```python
pixels = pixels / 255.0
```

原始像素范围是 $0 \leq x \leq 255$，归一化以后 $0 \leq x \leq 1$。

| 原始像素 | 归一化 |
| --- | --- |
| 0 | 0 |
| 64 | 0.251 |
| 128 | 0.502 |
| 255 | 1 |

这样做可以让输入数据处于相对统一的数值范围，通常有利于模型训练。

### 为什么使用 float32 和 int64？

```python
.astype("float32")
.astype("int64")
```

因为 PyTorch 对不同数据有类型要求：

- 图片特征：浮点数，参与矩阵运算。
- 分类标签：整数，表示类别编号。

最后：

```python
X = torch.from_numpy(pixels)
y = torch.from_numpy(labels)
```

把 NumPy 数组转换为 PyTorch Tensor。可以这样理解：

$$
X \in \mathbb{R}^{42000 \times 784}, \qquad y \in \mathbb{Z}^{42000}
$$

也就是 42000 张图片，每张图片 784 个特征。

## 四、理解模型：真正的核心只有一行

这是整段代码最重要的地方：

```python
class LogisticRegression(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        return self.linear(x)
```

我们逐行理解。

### 1. nn.Module 是什么？

```python
class LogisticRegression(nn.Module):
```

PyTorch 中，所有自定义神经网络模型通常都继承 `nn.Module`。它帮助我们管理：

- 模型参数
- 前向计算
- 梯度
- 模型状态
- 参数保存和加载

### 2. nn.Linear(784, 10) 是什么？

```python
self.linear = nn.Linear(784, 10)
```

这句话实际上创建了一个线性模型：

$$
Z = WX + b
$$

其中：

$$
W \in \mathbb{R}^{10 \times 784}, \qquad b \in \mathbb{R}^{10}
$$

因此参数总数：

$$
784 \times 10 + 10 = 7850
$$

也就是说，这个模型一共需要学习 7850 个参数。可以自己验证：

```python
print(sum(p.numel() for p in model.parameters()))
```

结果应该是：

```plaintext
7850
```

这 7850 个参数，就是模型在训练过程中不断调整的东西。

### 3. 为什么 x.view(-1, 784)？

```python
x = x.view(-1, 784)
```

原始图片是 $28 \times 28$，但是线性层需要接收一个 784 维向量，所以需要展平：

$$
28 \times 28 \rightarrow 784
$$

其中 `-1` 表示让 PyTorch 自动推断这一维的大小。例如：

```python
x.shape = (64, 28, 28)   # 展平前
x.shape = (64, 784)      # 展平后
```

64 表示一次输入 64 张图片。

### 4. forward 做了什么？

```python
return self.linear(x)
```

就是计算：

$$
Z = XW^T + b
$$

最终输出：

```python
outputs.shape = (64, 10)
```

每张图片对应 10 个得分。

这里有一个特别重要的知识点：

**模型没有在 forward 中调用 Softmax。** 这是有意为之，下一部分解释。

## 五、理解损失函数：CrossEntropyLoss

```python
criterion = nn.CrossEntropyLoss()
```

这是多分类问题中非常常用的损失函数。它内部结合了：

1. LogSoftmax
2. Negative Log Likelihood Loss（负对数似然损失）

假设一张图片的正确答案是 7，模型预测出来的概率：

$$
P = [0.01, 0.02, 0.01, 0.01, 0.03, 0.01, 0.02, 0.85, 0.02, 0.02]
$$

正确答案是 7，那么损失就是：

$$
\text{Loss} = -\log(0.85) \approx 0.163
$$

如果模型认为数字 7 的概率只有 0.01：

$$
\text{Loss} = -\log(0.01) \approx 4.605
$$

可以看出：

- 正确类别概率越高，损失越小。
- 正确类别概率越低，损失越大。

这就是为什么我们可以通过降低损失来训练模型。

### 为什么不需要手动 Softmax？

因为 `criterion = nn.CrossEntropyLoss()` 已经帮你处理了。因此正确写法是：

```python
outputs = model(images)
loss = criterion(outputs, labels_batch)
```

不要写成：

```python
outputs = torch.softmax(model(images), dim=1)
loss = criterion(outputs, labels_batch)
```

`CrossEntropyLoss` 期望接收原始 Logits，而不是已经转换的概率。

## 六、理解训练：模型究竟是如何学习的？

这是机器学习最核心的部分。

```python
for epoch in range(epochs):

    for images, labels_batch in train_loader:

        outputs = model(images)

        loss = criterion(outputs, labels_batch)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()
```

我们把它拆成四个动作：

一次训练迭代的过程：

1. **前向传播（Forward）**
   ```python
   outputs = model(images)
   ```
   输入图片，得到 10 个类别的预测得分。
2. **计算损失（Loss）**
   ```python
   loss = criterion(outputs, labels_batch)
   ```
   将预测结果和正确答案进行比较，计算错误程度。
3. **反向传播（Backward）**
   ```python
   optimizer.zero_grad()
   loss.backward()
   ```
   清除旧梯度，然后计算每个参数对损失的影响。
4. **更新参数（Update）**
   ```python
   optimizer.step()
   ```
   根据梯度调整模型参数，让下一次预测尽量更准确。

### 1. 梯度究竟是什么？

我们之前讨论过梯度下降。假设模型有一个参数 $w = 2$，当前损失函数是：

$$
L(w) = (w - 5)^2
$$

梯度：

$$
\frac{dL}{dw} = 2(w - 5)
$$

当 $w = 2$ 时：

$$
\frac{dL}{dw} = -6
$$

使用学习率 0.1：

$$
w_{\text{new}} = w - 0.1 \times (-6) = 2.6
$$

参数从 2 变成 2.6，损失下降了。

在 MNIST 中，情况完全一样。只不过：

- 不再只有一个参数，而是有 7850 个参数。
- 每个参数都有自己的梯度。
- PyTorch 自动计算这些梯度。

这就是 `loss.backward()` 的意义。

### 2. SGD 是什么？

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)
```

SGD 是随机梯度下降。这里：

- `model.parameters()`：需要优化的 7850 个参数。
- `lr=0.1`：学习率。

学习率决定每次调整参数的幅度。学习率太大，可能导致训练不稳定；太小，则可能训练得很慢。

### 3. 为什么 batch_size=64？

```python
train_loader = DataLoader(
    TensorDataset(train_X, train_y),
    batch_size=64,
    shuffle=True
)
```

你有 36000 张训练图片。如果一次全部输入模型，计算量比较大。因此分成小批次：

$$
36000 \div 64 \approx 563
$$

每个 Epoch 大约有 563 次参数更新。一个 Epoch 表示模型完整学习一遍训练集。训练 10 个 Epoch，就意味着模型重复学习 10 遍。

`shuffle=True` 则是每个 Epoch 打乱数据顺序，减少模型对数据排列顺序的依赖。

## 七、理解测试：如何知道模型是否学会了？

训练完毕：

```python
model.eval()
```

切换到评估模式。然后：

```python
with torch.no_grad():
```

关闭梯度计算。因为测试阶段不需要更新参数。

核心代码：

```python
outputs = model(images)
predictions = outputs.argmax(dim=1)
```

假设模型输出：

```python
[0.1, 0.2, 0.3, 0.05, 0.1,
 0.05, 0.1, 0.8, 0.1, 0.2]
```

最大值是 0.8，对应下标 7，所以 `predictions = 7`。

注意：这里实际上取的是 Logits 的最大值，而不是概率的最大值。但因为 Softmax 不改变各个得分之间的大小关系，所以结果完全相同。

最后计算准确率：

```python
accuracy = correct / total
```

例如测试图片 6000 张、预测正确 5400 张：

$$
\text{Accuracy} = \frac{5400}{6000} = 90\%
$$

就表示准确率为 90%。（本项目实际验证集准确率为 92.28%。）

## ⭐ 八、这段代码最值得思考的问题：为什么这么简单的模型就能识别数字？

这是我认为你应该重点思考的地方。

这个模型没有：

- 隐藏层
- 卷积层
- Attention
- 复杂的神经网络结构

只有一个 $784 \rightarrow 10$ 的线性变换。

**为什么它能识别手写数字？**

因为模型实际上在学习：

**什么样的像素组合，更符合某个数字的特征。**

例如数字 7：

- 上方可能存在一条横线。
- 右侧可能存在一条斜线。
- 左下方通常比较空白。

模型通过训练，逐渐调整 7 对应的 784 个权重。当一张图片输入时：

$$
z_7 = w_7^T x + b_7
$$

如果这些像素与模型学到的 7 的特征比较匹配，那么它就会得到比较高的得分。

**但这里存在一个明显的问题：**

**线性模型只能学习线性决策边界，无法很好地表达复杂的图像结构。**

例如同一个数字 7，可能有很多不同的写法：

- 有横线的 7。
- 没有横线的 7。
- 倾斜的 7。
- 比较圆润的 7。

线性模型不擅长处理这些复杂变化。

这就引出了下一步：神经网络。

> 一句话总结这一节：线性模型学到的是一套「像素位置 × 权重」的固定模板，模板匹配得好就能认对；但模板是固定的、决策边界是直的，笔画一歪、位置一移就可能失效——所以需要能组合出非线性特征的隐藏层。

## 九、下一步：从逻辑回归过渡到神经网络

现在我们的模型是：

**第一阶段：多分类逻辑回归**

```
784 个输入特征 → Linear(784, 10) → 10 个类别得分
```

我们可以思考：为什么不在中间增加一层？例如 $784 \rightarrow 128 \rightarrow 10$。这样就得到了：

**第二阶段：两层线性层 + 非线性激活**

```
784 个输入特征 → Linear(784, 128) → 128 个隐藏特征
              → ReLU 激活函数
              → Linear(128, 10)    → 10 个类别得分
```

代码只需要修改为：

```python
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.view(-1, 784)
        return self.network(x)
```

这里最关键的不是增加了 128 个神经元，而是增加了：

```python
nn.ReLU()
```

因为如果只是连续进行线性变换：

$$
W_2 (W_1 X + b_1) + b_2
$$

最终仍然可以合并为一次线性变换。

**只有引入非线性激活函数，才真正突破了单层线性模型的表达能力限制。**

这就是从逻辑回归进入神经网络的关键一步。

## 十、动手实验与学习路线

不要急着直接学习 CNN。建议先把这段逻辑回归代码真正掌握。

### 知识自测

1. `nn.Linear(784, 10)` 一共有多少个可训练参数？
   - A. 7840　B. 7850　C. 7940　D. 78410
2. 为什么 CrossEntropyLoss 不需要手动 Softmax？
   - A. 因为模型不需要概率
   - B. 因为它内部已经处理了 LogSoftmax
   - C. 因为 SGD 自动计算 Softmax
   - D. 因为 argmax 会计算 Softmax
3. 如果连续使用两层 Linear，中间不添加激活函数，会发生什么？
   - A. 一定成为 CNN
   - B. 仍然等价于一次线性变换
   - C. 自动变成 Softmax
   - D. 模型无法训练
4. 一个 Epoch 表示什么？
   - A. 更新一次参数
   - B. 处理一张图片
   - C. 完整遍历一遍训练数据
   - D. 训练一个神经元

<details>
<summary>参考答案</summary>

1. B（784 × 10 + 10 = 7850）
2. B（内部结合 LogSoftmax + NLLLoss）
3. B（线性变换的复合仍是线性变换）
4. C（完整遍历一遍训练数据）

</details>

### 建议学习路线

1. 多分类逻辑回归：理解 784 → 10。
2. 全连接神经网络：理解 784 → 128 → 10。
3. CNN：理解为什么图像需要局部特征提取。
4. Transformer：理解 Attention 如何处理序列中的关系。
5. 大语言模型：理解如何通过预测下一个 Token 学习语言。

你现在正在做的 MNIST 实验，实际上就是这条学习路线的第一个完整实践。

下一步建议直接做一个实验：**用同一份 MNIST 数据、同样的训练流程，分别训练逻辑回归和两层神经网络，比较它们的准确率。** 这样你就能用实验结果理解为什么需要神经网络，而不是仅仅记住神经网络的定义。
