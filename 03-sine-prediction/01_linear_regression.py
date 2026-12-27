r"""
01 回归版基线：用线性回归拟合正弦波，看看直线为什么弯不起来。

目标：输入时刻 t，预测该时刻正弦值 y = sin(t)，看只有一层的线性模型能做到什么程度。

数据：t 在 [-π, π] 上均匀取 1000 个点（刚好一个完整周期），y = sin(t)，按 8:2 随机切分训练/测试。
模型：y_hat = w * t + b（nn.Linear(1, 1)，只有 2 个参数，图像是一条直线）
损失：MSE = 1/n * sum((y_hat - y)^2)

核心公式：
    y_hat = w * t + b
    L     = 1/n * sum((y_hat - y)^2)
    dw    = 2/n * sum((y_hat - y) * t)
    db    = 2/n * sum(y_hat - y)

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 01_linear_regression.py

预期/实测输出（seed=42）：
    训练集: (800, 1), 测试集: (200, 1)
    可训练参数总数: 2
    Epoch 400, Loss: 0.1995
    Epoch 800, Loss: 0.1995
    Epoch 1000, Loss: 0.1995
    训练集 MSE: 0.1995
    测试集 MSE: 0.1873
    测试集 R²:  0.6120
    权重 w = 0.3016, 偏置 b = -0.0167

          t     真实 sin(t)    预测 y_hat      误差
     -3.142      0.0000      -0.9641    -0.9641
     -1.571     -1.0000      -0.4904     0.5096
     -0.785     -0.7071      -0.2536     0.4535
      0.000      0.0000      -0.0167    -0.0167
      0.785      0.7071       0.2201    -0.4870
      1.571      1.0000       0.4569    -0.5431
      3.142     -0.0000       0.9306     0.9306

为什么线性模型拟不好：
    1. 模型只有 2 个参数（斜率 w、截距 b），输出随 t 匀速变化；
       但正弦波的斜率 cos(t) 一直在变：+1 → 0 → -1 → 0 → +1，直线跟不上弯。
    2. 理论上，在 [-π, π] 上最优直线的解析解是 w = 3/π² ≈ 0.304、b = 0，
       最小可达 MSE = 0.5 - 3/π² ≈ 0.196，R² ≈ 0.608。
       实测 w=0.3016、MSE=0.1995，已经收敛到这个极限 ——
       不是没训好，而是模型本身只能表达直线，再训练也不会降。
    3. 误差集中在峰谷和两端：t=±π 处真值 0，直线给 ±0.93（误差约 0.95）；
       t=±π/2 处真值 ±1，直线只给 ±0.46（误差约 0.5）。
       直线用「斜着穿过」的方式尽量减小总误差，但弯的部分解释不了。
    4. R²=0.612 表示直线能解释约 61% 的方差，剩下约 39% 是曲率，线性模型无法表达。
"""

import math

import torch
from torch import nn

torch.manual_seed(42)

# 1. 造数据：一个完整周期 [-π, π]，1000 个点
t = torch.linspace(-math.pi, math.pi, 1000).unsqueeze(1)   # (1000, 1) 输入特征
y = torch.sin(t)                                           # (1000, 1) 目标值

# 随机打乱后 8:2 切分，保证训练集和测试集在整段区间上都有分布
perm = torch.randperm(len(t))
train_idx, test_idx = perm[:800], perm[800:]
train_t, train_y = t[train_idx], y[train_idx]
test_t, test_y = t[test_idx], y[test_idx]

print(f"训练集: {tuple(train_t.shape)}, 测试集: {tuple(test_t.shape)}")

# 2. 模型：一条直线 y_hat = w * t + b（只有 2 个参数）
model = nn.Linear(1, 1)
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 4. 训练
for epoch in range(1000):
    loss = loss_fn(model(train_t), train_y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 5. 评估
model.eval()
with torch.no_grad():
    train_mse = loss_fn(model(train_t), train_y).item()
    test_pred = model(test_t)
    test_mse = loss_fn(test_pred, test_y).item()
    r2 = 1 - test_mse / test_y.var(unbiased=False).item()

print(f"训练集 MSE: {train_mse:.4f}")
print(f"测试集 MSE: {test_mse:.4f}")
print(f"测试集 R²:  {r2:.4f}")
print(f"权重 w = {model.weight.item():.4f}, 偏置 b = {model.bias.item():.4f}")

# 6. 关键位置对照：直线预测值 vs 真实正弦值
probe_t = torch.tensor([[-math.pi], [-math.pi / 2], [-math.pi / 4],
                        [0.0], [math.pi / 4], [math.pi / 2], [math.pi]])
probe_y = torch.sin(probe_t)

with torch.no_grad():
    probe_pred = model(probe_t)

print("\n      t     真实 sin(t)    预测 y_hat      误差")
for ti, yi, pi in zip(probe_t.squeeze(1), probe_y.squeeze(1), probe_pred.squeeze(1)):
    print(f"{ti.item():7.3f} {yi.item():11.4f} {pi.item():12.4f} {pi.item() - yi.item():10.4f}")
