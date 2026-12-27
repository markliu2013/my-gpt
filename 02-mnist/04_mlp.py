r"""
第二步：用普通神经网络（全连接网络 / MLP）识别 MNIST 手写数字。

和 01 的逻辑回归相比，只改了模型和优化器：
    输入 784 维像素
    → Linear(784, 128)   （128 个隐藏神经元）
    → ReLU               （非线性激活，关键）
    → Linear(128, 10)    （10 个类别的得分 logits）
数据读取和切分在 common.py（load_train_data / split_train_val）。

核心公式：
    h = ReLU(xW1 + b1)        W1: 784×128, b1: 128
    z = hW2 + b2              W2: 128×10,  b2: 10
    Loss = CrossEntropyLoss(z, y)   （内部含 Softmax，forward 里不要再写 Softmax）

参数量：
    784×128 + 128 = 100,480
    128×10  + 10  = 1,290
    合计 101,770

运行命令（在 02-mnist 目录下）：
    ..\.venv\Scripts\python.exe 04_mlp.py

预期输出（实测，CPU 约 11 秒）：
    Epoch 1, Loss: 0.4194
    Epoch 2, Loss: 0.1968
    ...
    Epoch 10, Loss: 0.0309
    测试准确率: 97.30%
（逻辑回归 01 的验证准确率是 92.28%，多出来的约 5 个百分点来自隐藏层 + ReLU）
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import load_train_data, split_train_val

# 固定随机种子，保证每次运行结果可复现
torch.manual_seed(42)

# 1. 读取数据并归一化（与 01 完全一致，见 common.py）
X, y = load_train_data()

print(f"数据形状: X = {tuple(X.shape)}, y = {tuple(y.shape)}")
print(f"标签取值: {y.unique().tolist()}")

# 没有单独的 test.csv，就从 42,000 条里划出 36,000 训练 + 6,000 验证
train_X, train_y, test_X, test_y = split_train_val(X, y)

train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=64)

# 2. 定义全连接神经网络：784 → 128 → 10


class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, 128),   # 784 个像素 → 128 个隐藏特征
            nn.ReLU(),             # 非线性激活：负数变 0，正数保留
            nn.Linear(128, 10),    # 128 个隐藏特征 → 10 个类别得分
        )

    def forward(self, x):
        # 将 28×28 图片展平为 784 个特征
        x = x.view(-1, 784)
        # 输出 10 个类别的得分（logits），Softmax 由 CrossEntropyLoss 内部完成
        return self.network(x)


model = MLP()
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器
criterion = nn.CrossEntropyLoss()                        # 内部包含 Softmax + 负对数似然
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # 多层网络用 Adam 比 SGD 收敛快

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
        predictions = outputs.argmax(dim=1)           # 得分最大的类别
        correct += (predictions == labels_batch).sum().item()
        total += labels_batch.size(0)

accuracy = correct / total
print(f"测试准确率: {accuracy * 100:.2f}%")
