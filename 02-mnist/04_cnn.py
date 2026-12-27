r"""
第四步：小型 CNN + 数据增强识别 MNIST，并直接生成 Kaggle 提交文件。

与 01/02 的差别：
1. 模型从一层线性层换成 LeNet 风格的小卷积网络（Conv → ReLU → Pool ×2 + 全连接）
2. 训练时在线数据增强：随机旋转 ±10°、平移 ±2 像素、缩放 0.9~1.1
   （环境没有 torchvision，用 F.affine_grid + F.grid_sample 纯 torch 实现）
3. 用全部 42,000 条 data/train.csv 训练，预测 data/test.csv，
   生成 outputs/submission_cnn.csv（列名 ImageId,Label，28000 行）
   数据读取和提交文件的读写在 common.py。

预期 Kaggle 准确率约 99.2%~99.5%（逻辑回归是 92.28%）。
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import load_test_data, load_train_data, predict, save_submission

torch.manual_seed(42)

# 1. 读数据（见 common.py），并 reshape 成卷积需要的 2D 形状 (N, 1, 28, 28)
X_train, y_train = load_train_data()
X_test = load_test_data()

X_train = X_train.view(-1, 1, 28, 28)
X_test = X_test.view(-1, 1, 28, 28)

print(f"训练集: {tuple(X_train.shape)}, 测试集: {tuple(X_test.shape)}")

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)


# 2. 数据增强：随机仿射变换（旋转 + 平移 + 缩放）
def random_affine(images):
    """对 (N, 1, 28, 28) 的 batch 随机旋转 ±10°、平移 ±2 像素、缩放 0.9~1.1。"""
    n = images.size(0)

    angle = (torch.rand(n) * 2 - 1) * (10 * math.pi / 180)   # 旋转角度（弧度）
    shift = 2.0 * 2.0 / 28.0                                 # 2 像素对应的归一化坐标
    tx = (torch.rand(n) * 2 - 1) * shift                     # 水平平移
    ty = (torch.rand(n) * 2 - 1) * shift                     # 垂直平移
    scale = 0.9 + torch.rand(n) * 0.2                        # 0.9 ~ 1.1

    cos, sin = torch.cos(angle), torch.sin(angle)

    # 每个样本一个 2×3 仿射矩阵，交给 affine_grid 生成采样网格
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = cos / scale
    theta[:, 0, 1] = -sin / scale
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin / scale
    theta[:, 1, 1] = cos / scale
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, images.size(), align_corners=False)
    # padding_mode="zeros"：黑底 0 填充，旋转/平移后露出的边缘也是黑色
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


# 3. 模型：小型 CNN（LeNet 风格）
class SmallCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # (N, 8, 28, 28)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # (N, 8, 14, 14)
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # (N, 16, 14, 14)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # (N, 16, 7, 7)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 64),                   # 784 → 64
            nn.ReLU(),
            nn.Linear(64, 10),                           # 64 → 10 个类别
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = SmallCNN()
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 4. 损失函数和优化器（Adam 对卷积网络收敛比 SGD 快）
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 5. 训练：每个 epoch 都对每个 batch 重新做一次随机增强
epochs = 15

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for images, labels_batch in train_loader:
        images = random_affine(images)                 # 在线数据增强
        outputs = model(images)
        loss = criterion(outputs, labels_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")

# 6. 关闭增强，在训练集上核对拟合情况（训练集准确率，不是泛化指标）
model.eval()
correct = 0

with torch.no_grad():
    for images, labels_batch in DataLoader(TensorDataset(X_train, y_train), batch_size=256):
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels_batch).sum().item()

print(f"训练集准确率（无增强）: {correct / len(y_train) * 100:.2f}%")

# 7. 预测测试集并写出 Kaggle 提交文件（见 common.py）
predictions = predict(model, X_test)
save_submission(predictions, "submission_cnn.csv")
