r"""
第一步：多分类逻辑回归（Softmax Regression）识别 MNIST 手写数字。

输入：28×28 图片展平成 784 维向量（像素值归一化到 0~1）
模型：只有一层 nn.Linear(784, 10)，没有隐藏层
输出：10 个类别的得分，经 CrossEntropyLoss 内部的 Softmax 变成概率
"""

from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# 固定随机种子，保证每次运行结果可复现
torch.manual_seed(42)

# 数据路径：项目根目录下的 data/train.csv（42,000 行：label + 784 个像素）
DATA_PATH = Path(__file__).resolve().parent / "data" / "train.csv"

# 1. 读取数据并归一化

df = pd.read_csv(DATA_PATH)
labels = df.iloc[:, 0].values.astype("int64")
pixels = df.iloc[:, 1:].values.astype("float32") / 255.0  # 归一化到 0~1

X = torch.from_numpy(pixels)
y = torch.from_numpy(labels)

print(f"数据形状: X = {tuple(X.shape)}, y = {tuple(y.shape)}")
print(f"标签取值: {y.unique().tolist()}")

# 没有单独的 test.csv，就从 42,000 条里划出 36,000 训练 + 6,000 验证
train_X, train_y = X[:36000], y[:36000]
test_X, test_y = X[36000:], y[36000:]

train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=64)

# 2. 定义逻辑回归模型


class LogisticRegression(nn.Module):

    def __init__(self):
        super().__init__()
        # 784 个输入特征，10 个输出类别（只有一层线性变换）
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        # 将 28×28 图片展平为 784 个特征
        x = x.view(-1, 784)
        # 输出 10 个类别的得分
        return self.linear(x)


model = LogisticRegression()
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器
criterion = nn.CrossEntropyLoss()        # 内部包含 Softmax + 负对数似然
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 4. 训练
epochs = 10

for epoch in range(epochs):
    total_loss = 0.0

    for images, labels_batch in train_loader:
        outputs = model(images)                        # 前向计算
        loss = criterion(outputs, labels_batch)        # 计算损失
        optimizer.zero_grad()                          # 清空旧梯度
        loss.backward()                                # 反向传播算梯度
        optimizer.step()                               # 更新参数
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")

# 5. 测试
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels_batch in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)           # 概率最大的类别
        correct += (predictions == labels_batch).sum().item()
        total += labels_batch.size(0)

accuracy = correct / total
print(f"测试准确率: {accuracy * 100:.2f}%")
