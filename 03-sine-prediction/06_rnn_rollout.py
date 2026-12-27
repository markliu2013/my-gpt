r"""
06 RNN 滚动预测正弦波（手写版）

数据：sin(x)，x 在 [0, 100] 上均匀取 2000 点（固定频率，步长 100/1999，约 125.6 个点一个周期）
任务：用过去 20 个点预测下一个点；训练完拿最后 20 个点当起点，用模型自己的预测
      滚动外推未来 200 步（自回归），并画出原始波形 + 预测曲线。
模型：nn.RNN(input_size=1, hidden_size=32, batch_first=True) → Linear(32, 1)
      参数量：32×1 + 32×32 + 32 + 32 + 33 = 1,153
训练：全部样本、全批量、MSE、Adam(lr=0.001)、100 epochs

和 05_rnn_window.py 的区别：
    05 是「窗口 4 步、变频率、只预测 1 步」的对照实验；
    这份是「窗口 20 步、固定频率、用预测值滚动外推 200 步」，
    更接近真正的「生成未来」用法。没有固定随机种子，每次运行结果会略有不同。

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 06_rnn_rollout.py

实测输出（本机以 MPLBACKEND=Agg 无界面模式验证，正常运行时最后会弹出 matplotlib 窗口）：
    Epoch 10, Loss: 0.425970
    Epoch 20, Loss: 0.269033
    Epoch 30, Loss: 0.062265
    Epoch 40, Loss: 0.037876
    Epoch 50, Loss: 0.020863
    Epoch 60, Loss: 0.012201
    Epoch 70, Loss: 0.011009
    Epoch 80, Loss: 0.009520
    Epoch 90, Loss: 0.008217
    Epoch 100, Loss: 0.007328
    （没有固定随机种子，每次运行的数值会略有不同。）
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1. 生成正弦波数据
x = np.linspace(0, 100, 2000)
data = np.sin(x)
# 转换为 Tensor
data = torch.tensor(data, dtype=torch.float32)

# 2. 制作训练数据
# 使用过去 20 个数据，预测下一个数据
WINDOW_SIZE = 20
X = []
Y = []
for i in range(len(data) - WINDOW_SIZE):
    X.append(data[i:i + WINDOW_SIZE])
    Y.append(data[i + WINDOW_SIZE])
X = torch.stack(X).unsqueeze(-1)
Y = torch.stack(Y).unsqueeze(-1)
# X: [样本数, 20, 1]
# Y: [样本数, 1]

# 3. 定义 RNN 模型
class RNN(nn.Module):

    def __init__(self):
        super().__init__()
        # 循环神经网络
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=32,
            batch_first=True
        )
        # 将隐藏状态转换成预测值
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        # output: 每个时间步的隐藏状态
        # hidden: 最后一个时间步的隐藏状态
        output, hidden = self.rnn(x)
        # 取最后一个时间步
        last_output = output[:, -1, :]
        # 预测下一个数值
        return self.fc(last_output)


# 4. 创建模型
model = RNN()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# 5. 训练模型
for epoch in range(100):
    prediction = model(X)
    loss = loss_fn(prediction, Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.6f}"
        )

# 6. 预测未来数据
model.eval()
# 取最后 20 个数据作为初始输入
input_seq = data[-WINDOW_SIZE:].reshape(
    1, WINDOW_SIZE, 1
)
predictions = []
with torch.no_grad():
    for _ in range(200):
        # 预测下一个点
        next_value = model(input_seq)
        predictions.append(next_value.item())
        # 删除最早的点，加入最新预测值
        input_seq = torch.cat(
            [
                input_seq[:, 1:, :],
                next_value.reshape(1, 1, 1)
            ],
            dim=1
        )

# 7. 绘制结果
plt.figure(figsize=(12, 5))
plt.plot(
    np.arange(len(data)),
    data.numpy(),
    label="Original"
)
future_x = np.arange(
    len(data),
    len(data) + len(predictions)
)
plt.plot(
    future_x,
    predictions,
    label="RNN Prediction"
)
plt.legend()
plt.title("RNN Sine Wave Prediction")
plt.show()
