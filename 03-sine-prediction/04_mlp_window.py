r"""
04 滑窗版 MLP：从最近 4 个点预测下一个点，非线性带来的差距。

和 03 用同一个数据集（common.py：K=4，ω∈[0.5, 2.0]，20,000 训练 / 2,000 测试），
只把模型从线性回归换成 MLP：
    Linear(4, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1)
损失仍为 MSE；优化器 Adam lr=1e-3，batch 256，30 epochs。

参数量：
    4×64  + 64 = 320
    64×64 + 64 = 4,160
    64×1  + 1  = 65
    合计 4,545

为什么 MLP 能做好而线性不行：
    线性模型对所有频率共用同一组固定权重，相当于只用同一个 2cos(ω)；
    MLP 的 Tanh 隐藏层能从 4 个点的「形状」里读出频率和相位，
    对每条波动态地外推下一个点 —— 这就是从窗口到答案的非线性映射。

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 04_mlp_window.py

预期/实测输出（seed=42, Adam lr=1e-3, batch 256, 30 epochs，CPU 约 6.5 秒）：
    训练集: X = (20000, 4), y = (20000,)
    测试集: X = (2000, 4), y = (2000,)
    可训练参数总数: 4545
    Epoch 5, Loss: 0.010926
    Epoch 10, Loss: 0.001502
    Epoch 15, Loss: 0.000667
    Epoch 20, Loss: 0.000316
    Epoch 25, Loss: 0.000195
    Epoch 30, Loss: 0.000119
    训练集 MSE: 0.000119
    测试集 MSE: 0.000111
    测试集 R²:  0.99978
    测试集最大绝对误差: 0.0811

    测试集前 5 条样例：
    窗口 [ 0.648  0.951  0.075 -0.894]  真实 -0.7541  预测 -0.7561  误差 -0.0019
    窗口 [ 0.209  0.845  0.974  0.520]  真实 -0.2457  预测 -0.2438  误差 +0.0019
    窗口 [-0.586 -0.592  0.948  0.013]  真实 -0.9559  预测 -0.9471  误差 +0.0088
    窗口 [-0.958 -0.257  0.688  0.978]  真实  0.3370  预测  0.3484  误差 +0.0114
    窗口 [ 0.347  0.881  0.974  0.581]  真实 -0.1016  预测 -0.0959  误差 +0.0056

和 03 线性基线对比：
    线性：5 个参数，测试 MSE 0.1035，R² 0.7951，样例误差最大到 0.44
    MLP：4,545 个参数，测试 MSE 0.000111，R² 0.99978，最大绝对误差 0.081
    MSE 降到约 1/930，而且训练/测试 MSE 几乎一样（没有过拟合）。
    同样的 4 个输入、同样的目标，差距全部来自 Tanh 非线性：
    隐藏层从 4 个点的起伏中读出频率/相位，再对每条波动态外推。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import WINDOW, load_data

# 固定随机种子，保证结果可复现
torch.manual_seed(42)

# 1. 读取滑窗数据（与 03 完全一致，见 common.py）
X_train, y_train, X_test, y_test = load_data()
print(f"训练集: X = {tuple(X_train.shape)}, y = {tuple(y_train.shape)}")
print(f"测试集: X = {tuple(X_test.shape)}, y = {tuple(y_test.shape)}")

train_loader = DataLoader(
    TensorDataset(X_train, y_train.unsqueeze(1)), batch_size=256, shuffle=True
)

# 2. 定义 MLP：4 → 64 → 64 → 1
model = nn.Sequential(
    nn.Linear(WINDOW, 64),   # 4 个历史值 → 64 个隐藏特征
    nn.Tanh(),               # 非线性激活：让模型能根据频率弯折
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 1),        # 输出下一个点的预测值
)
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4. 训练
epochs = 30

for epoch in range(epochs):
    for xb, yb in train_loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            train_loss = loss_fn(model(X_train), y_train.unsqueeze(1)).item()
        print(f"Epoch {epoch + 1}, Loss: {train_loss:.6f}")

# 5. 评估
model.eval()
with torch.no_grad():
    train_pred = model(X_train).squeeze(1)
    test_pred = model(X_test).squeeze(1)

train_mse = ((train_pred - y_train) ** 2).mean().item()
test_mse = ((test_pred - y_test) ** 2).mean().item()
test_r2 = 1 - test_mse / y_test.var(unbiased=False).item()
max_err = (test_pred - y_test).abs().max().item()

print(f"训练集 MSE: {train_mse:.6f}")
print(f"测试集 MSE: {test_mse:.6f}")
print(f"测试集 R²:  {test_r2:.5f}")
print(f"测试集最大绝对误差: {max_err:.4f}")

# 6. 看同样 5 条测试样本：窗口 → 真实的下一点 → MLP 的预测
print("\n测试集前 5 条样例：")
for i in range(5):
    window_str = " ".join(f"{v:6.3f}" for v in X_test[i].tolist())
    print(f"窗口 [{window_str}]  真实 {y_test[i].item():7.4f}  "
          f"预测 {test_pred[i].item():7.4f}  误差 {test_pred[i].item() - y_test[i].item():+7.4f}")
