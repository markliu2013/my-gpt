r"""
02 用 MLP 拟合正弦波：加入隐藏层 + 非线性激活，直线终于能弯了。

和 01_linear_regression.py 相比，只改了模型和优化器：
    01：Linear(1, 1)                         只有一层线性变换，函数图像是直线
    02：Linear(1, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1)
数据（t∈[-π,π] 1000 点、seed=42、800/200 随机切分）和损失（MSE）与 01 完全一致。
激活函数用 Tanh 而不是 ReLU：正弦波是光滑曲线，Tanh 也光滑且输出有界，拟合更自然。

核心公式：
    h1    = tanh(t  W1 + b1)      W1: 64×1,  b1: 64
    h2    = tanh(h1 W2 + b2)      W2: 64×64, b2: 64
    y_hat = h2 W3 + b3            W3: 1×64,  b3: 1
    Loss  = 1/n * sum((y_hat - y)^2)

参数量：
    1×64  + 64 = 128
    64×64 + 64 = 4,160
    64×1  + 1  = 65
    合计 4,353

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 02_mlp.py

预期/实测输出（seed=42, Adam lr=0.003, 3000 epochs，CPU 约 2 秒）：
    训练集: (800, 1), 测试集: (200, 1)
    可训练参数总数: 4353
    Epoch 600, Loss: 0.000005
    Epoch 1200, Loss: 0.000001
    Epoch 1800, Loss: 0.000006
    Epoch 2400, Loss: 0.000001
    Epoch 3000, Loss: 0.000001
    训练集 MSE: 0.000001
    测试集 MSE: 0.000001
    测试集 R²:  1.00000
    测试集最大绝对误差: 0.0044

          t     真实 sin(t)    预测 y_hat      误差
     -3.142      0.0000      -0.0048    -0.0048
     -1.571     -1.0000      -1.0000    -0.0000
     -0.785     -0.7071      -0.7068     0.0003
      0.000      0.0000      -0.0002    -0.0002
      0.785      0.7071       0.7072     0.0001
      1.571      1.0000       0.9996    -0.0004
      3.142     -0.0000       0.0039     0.0039

和 01 线性回归对比：
    线性回归：2 个参数，测试 MSE 0.1873，R² 0.6120，峰谷误差约 0.5
    MLP：     4,353 个参数，测试 MSE ≈ 1e-6，R² 1.00000，最大误差 0.0044
    MSE 降了约 18 万倍。关键不是参数多，而是 Tanh 带来的非线性：
    Linear 不带激活堆多少层都等价于一条直线；有了非线性激活，
    隐藏层先把 t 映射到 64 维特征，再组合出弯曲的形状。
    （Loss 在 1e-6 量级上下波动是 Adam 在极小值附近步长的正常抖动，不是发散。）
"""

import math

import torch
from torch import nn

# 固定随机种子：和 01 一样，所以数据切分也完全一样
torch.manual_seed(42)

# 1. 造数据（与 01 完全相同）
t = torch.linspace(-math.pi, math.pi, 1000).unsqueeze(1)   # (1000, 1)
y = torch.sin(t)                                           # (1000, 1)
perm = torch.randperm(len(t))
train_idx, test_idx = perm[:800], perm[800:]
train_t, train_y = t[train_idx], y[train_idx]
test_t, test_y = t[test_idx], y[test_idx]

print(f"训练集: {tuple(train_t.shape)}, 测试集: {tuple(test_t.shape)}")


# 2. 定义 MLP：1 → 64 → 64 → 1，两个隐藏层都用 Tanh
class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 64),     # 输入时刻 t → 64 个隐藏特征
            nn.Tanh(),            # 非线性激活：没有它，堆几层都等价于一条直线
            nn.Linear(64, 64),    # 64 个特征 → 64 个特征
            nn.Tanh(),
            nn.Linear(64, 1),     # 64 个特征 → 预测的 sin(t)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器（和 01 一样用 MSE，优化器换成 Adam）
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# 4. 训练
epochs = 3000

for epoch in range(epochs):
    loss = loss_fn(model(train_t), train_y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 600 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# 5. 评估
model.eval()
with torch.no_grad():
    train_mse = loss_fn(model(train_t), train_y).item()
    test_pred = model(test_t)
    test_mse = loss_fn(test_pred, test_y).item()
    r2 = 1 - test_mse / test_y.var(unbiased=False).item()
    max_err = (test_pred - test_y).abs().max().item()

print(f"训练集 MSE: {train_mse:.6f}")
print(f"测试集 MSE: {test_mse:.6f}")
print(f"测试集 R²:  {r2:.5f}")
print(f"测试集最大绝对误差: {max_err:.4f}")

# 6. 关键位置对照：MLP 预测值 vs 真实正弦值
probe_t = torch.tensor([[-math.pi], [-math.pi / 2], [-math.pi / 4],
                        [0.0], [math.pi / 4], [math.pi / 2], [math.pi]])
probe_y = torch.sin(probe_t)

with torch.no_grad():
    probe_pred = model(probe_t)

print("\n      t     真实 sin(t)    预测 y_hat      误差")
for ti, yi, pi in zip(probe_t.squeeze(1), probe_y.squeeze(1), probe_pred.squeeze(1)):
    print(f"{ti.item():7.3f} {yi.item():11.4f} {pi.item():12.4f} {pi.item() - yi.item():10.4f}")
