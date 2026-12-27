r"""
05 滑窗版 RNN：把最近的 4 个点按时间顺序逐个喂给 RNN，再预测下一个点。

数据和 03 / 04 完全一样（common.py：K=4，ω∈[0.5, 2.0]，20,000 训练 / 2,000 测试），
只把模型换成 RNN：

    x_1, x_2, x_3, x_4（4 个历史值，按时间顺序逐个输入）
        ↓  RNN，hidden_size=64（默认 Tanh）
    h_1 → h_2 → h_3 → h_4      每个时间步：h_t = tanh(x_t W_x + h_{t-1} W_h + b)
        ↓  取最后一步的隐藏状态 h_4
    Linear(64, 1) → y_hat（下一个点的预测值）
    Loss = MSE

参数量：
    weight_ih_l0 (64×1)  = 64
    weight_hh_l0 (64×64) = 4,096
    bias_ih_l0   (64)    = 64
    bias_hh_l0   (64)    = 64
    Linear(64, 1)        = 65
    合计 4,353（和 02 的 MLP 恰好一样多）

和 MLP（04）的区别：
    MLP 把 4 个点当成 4 个并列的特征一次吃进去，谁在前谁在后要靠自己记；
    RNN 按 x_1 → x_2 → x_3 → x_4 的顺序一步步读，用隐藏状态 h_t 传递「前面发生了什么」，
    序列的先后顺序是模型结构自带的。隐藏状态从 h_1 一路传到 h_4，
    梯度也要沿时间反向传播（BPTT）。
    因为这个窗口只有 4 步，RNN 的优势还不太明显；序列变长后差别才会拉开。

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 05_rnn_window.py

预期/实测输出（seed=42, Adam lr=3e-3, batch 256, 60 epochs，CPU 约 15 秒）：
    训练集: X = (20000, 4), y = (20000,)
    测试集: X = (2000, 4), y = (2000,)
    可训练参数总数: 4353
    Epoch 10, Loss: 0.002953
    Epoch 20, Loss: 0.000695
    Epoch 30, Loss: 0.001652
    Epoch 40, Loss: 0.000393
    Epoch 50, Loss: 0.000093
    Epoch 60, Loss: 0.000046
    训练集 MSE: 0.000046
    测试集 MSE: 0.000044
    测试集 R²:  0.99991
    测试集最大绝对误差: 0.0289

    测试集前 5 条样例：
    窗口 [ 0.648  0.951  0.075 -0.894]  真实 -0.7541  预测 -0.7537  误差 +0.0004
    窗口 [ 0.209  0.845  0.974  0.520]  真实 -0.2457  预测 -0.2481  误差 -0.0023
    窗口 [-0.586 -0.592  0.948  0.013]  真实 -0.9559  预测 -0.9463  误差 +0.0095
    窗口 [-0.958 -0.257  0.688  0.978]  真实  0.3370  预测  0.3382  误差 +0.0012
    窗口 [ 0.347  0.881  0.974  0.581]  真实 -0.1016  预测 -0.0946  误差 +0.0070

和 03 / 04 对比（同一份数据、同一个 MSE）：
    线性（03）：5 参数，测试 MSE 0.1035，R² 0.7951
    MLP（04）： 4,545 参数，测试 MSE 0.000111，R² 0.99978，30 epochs 约 6.5 秒
    RNN（05）： 4,353 参数，测试 MSE 0.000044，R² 0.99991，60 epochs 约 15 秒
    RNN 的误差比 MLP 又小一半多，但收敛更慢：lr=3e-3 下 20 epochs 时测试 MSE
    才 0.000712、40 epochs 0.000414，60 epochs 才到 0.000044——
    梯度要沿 4 个时间步反向传播（BPTT），优化比 MLP 费劲。
    （训练过程中 Loss 有上下波动，是 Adam 步长的正常抖动。）
    这个任务窗口只有 4 步，RNN 的顺序结构还没真正发挥威力；
    历史变长（如 20 步以上）或依赖更长时，RNN / 注意力的优势才会明显。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import WINDOW, load_data

# 固定随机种子，保证结果可复现
torch.manual_seed(42)

# 1. 读取滑窗数据（与 03 / 04 完全一致，见 common.py）
X_train, y_train, X_test, y_test = load_data()
print(f"训练集: X = {tuple(X_train.shape)}, y = {tuple(y_train.shape)}")
print(f"测试集: X = {tuple(X_test.shape)}, y = {tuple(y_test.shape)}")

train_loader = DataLoader(
    TensorDataset(X_train, y_train.unsqueeze(1)), batch_size=256, shuffle=True
)


# 2. 定义 RNN：逐时间步读入 4 个点，取最后一步的隐藏状态做预测
class RNNPredictor(nn.Module):

    def __init__(self, hidden_size=64):
        super().__init__()
        # input_size=1：每个时间步只输入一个标量（一个采样点的值）
        # batch_first=True：输入形状按 (batch, 时间步长, 特征数) 排列
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)   # 隐藏状态 → 下一个点的预测值

    def forward(self, x):
        # x: (batch, WINDOW) → (batch, WINDOW, 1)：把每个采样点拆成一个时间步
        out, _ = self.rnn(x.unsqueeze(-1))
        # out: (batch, WINDOW, hidden_size)，out[:, -1, :] 就是走完 WINDOW 步后的 h_K
        return self.head(out[:, -1, :])


model = RNNPredictor(hidden_size=64)
print(f"可训练参数总数: {sum(p.numel() for p in model.parameters())}")

# 3. 损失函数和优化器
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

# 4. 训练（RNN 需要沿时间反向传播，比 MLP 收敛慢一些，所以 60 epochs）
epochs = 60

for epoch in range(epochs):
    for xb, yb in train_loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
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

# 6. 看同样 5 条测试样本：窗口 → 真实的下一点 → RNN 的预测
print("\n测试集前 5 条样例：")
for i in range(5):
    window_str = " ".join(f"{v:6.3f}" for v in X_test[i].tolist())
    print(f"窗口 [{window_str}]  真实 {y_test[i].item():7.4f}  "
          f"预测 {test_pred[i].item():7.4f}  误差 {test_pred[i].item() - y_test[i].item():+7.4f}")
