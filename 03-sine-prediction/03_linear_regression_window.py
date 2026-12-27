r"""
03 滑窗版基线：用最近 4 个点预测下一个点，线性回归能做到多少？

任务：给一条随机频率正弦波的最近 4 个采样点，预测第 5 个点（数据见 common.py）。
模型：y_hat = w1*x1 + w2*x2 + w3*x3 + w4*x4 + b（就是 nn.Linear(4, 1)）

求解：MSE 的线性回归有闭式解，直接用最小二乘求出「最优」的那组 w、b，
     不依赖学习率 / 训练轮数，作为基线最公平。

核心公式：
    y_hat = X @ w + b
    w, b = argmin 1/n * sum((y_hat - y)^2)       # torch.linalg.lstsq 直接给出最优解

为什么线性模型在这个任务上不够用：
    固定频率 ω 时，正弦满足精确的线性递推
        sin(θ + ω) = 2cos(ω)·sin(θ) - sin(θ - ω)
    ω 固定 → 系数固定 → 线性模型拿最近 2 个点就能 100% 预测。
    但这里每条波频率不同，2cos(ω) 从 +1.755 变到 -0.832，正负号都反了，
    一组固定权重没法同时满足所有频率，只能折中取平均。

运行（在 03-sine-prediction 目录下）：
    ..\.venv\Scripts\python.exe 03_linear_regression_window.py

预期/实测输出（seed=42/43）：
    训练集: X = (20000, 4), y = (20000,)
    测试集: X = (2000, 4), y = (2000,)
    可训练参数总数: 5
    权重 w: [-0.7138, 0.8249, -1.4088, 0.9281]
    偏置 b: 0.0003
    训练集 MSE: 0.1121, R²: 0.7735
    测试集 MSE: 0.1035, R²: 0.7951

    测试集前 5 条样例：
    窗口 [ 0.648  0.951  0.075 -0.894]  真实 -0.7541  预测 -0.6129  误差 +0.1412
    窗口 [ 0.209  0.845  0.974  0.520]  真实 -0.2457  预测 -0.3420  误差 -0.0963
    窗口 [-0.586 -0.592  0.948  0.013]  真实 -0.9559  预测 -1.3943  误差 -0.4384
    窗口 [-0.958 -0.257  0.688  0.978]  真实  0.3370  预测  0.4103  误差 +0.0733
    窗口 [ 0.347  0.881  0.974  0.581]  真实 -0.1016  预测 -0.3540  误差 -0.2525

怎么读这些数字：
    - R²=0.7951：最优线性模型能解释约 80% 的方差，剩下约 20% 解释不了
      （测试集 MSE 0.1035，而 y 的方差约 0.497）。窗口里有 4 个点可以组合，
      线性已经比「时间→sin(t)」的 0.61 强很多，但离 0.999 还差得远。
    - 权重 [-0.71, 0.82, -1.41, 0.93] 正负交替，最后两个位置一正一负，
      是在模仿递推 sin(t+1) = 2cos(ω)·sin(t) - sin(t-1)；
      但 2cos(ω) 随频率变化，固定权重只能折中，于是有的样本误差小（0.07），
      有的样本误差大到 0.44。
    - 这不是没训好：最小二乘给的就是全局最优线性解，再训练也降不下去。
"""

import torch

from common import WINDOW, load_data

# 1. 读取滑窗数据（和 04 完全一样，见 common.py）
X_train, y_train, X_test, y_test = load_data()
print(f"训练集: X = {tuple(X_train.shape)}, y = {tuple(y_train.shape)}")
print(f"测试集: X = {tuple(X_test.shape)}, y = {tuple(y_test.shape)}")

# 2. 最小二乘求最优线性模型：给 X 末尾拼一列 1 代表偏置 b
A_train = torch.cat([X_train, torch.ones(len(X_train), 1)], dim=1)
solution = torch.linalg.lstsq(A_train, y_train.unsqueeze(1)).solution
w = solution[:WINDOW].squeeze(1)
b = solution[WINDOW].item()

print(f"可训练参数总数: {WINDOW + 1}")
print("权重 w:", [round(v, 4) for v in w.tolist()])
print(f"偏置 b: {b:.4f}")

# 3. 评估
with torch.no_grad():
    train_pred = X_train @ w + b
    test_pred = X_test @ w + b


def report(name, pred, y):
    mse = ((pred - y) ** 2).mean().item()
    r2 = 1 - mse / y.var(unbiased=False).item()
    print(f"{name} MSE: {mse:.4f}, R²: {r2:.4f}")


report("训练集", train_pred, y_train)
report("测试集", test_pred, y_test)

# 4. 看几条测试样本：窗口 → 真实的下一点 → 线性模型的预测
print("\n测试集前 5 条样例：")
for i in range(5):
    window_str = " ".join(f"{v:6.3f}" for v in X_test[i].tolist())
    print(f"窗口 [{window_str}]  真实 {y_test[i].item():7.4f}  "
          f"预测 {test_pred[i].item():7.4f}  误差 {test_pred[i].item() - y_test[i].item():+7.4f}")
