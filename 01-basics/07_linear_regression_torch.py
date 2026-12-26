"""
04 线性回归（Linear Regression）—— PyTorch 版

对照 04_linear_regression.py（纯 NumPy 手写版）：
    NumPy 版手写了四步：预测 -> 误差 -> 梯度公式 -> 手改参数。
    PyTorch 版这四步分别交给：
        1. 预测：y_hat = model(X)              # nn.Linear(1, 1) 里就是 X @ w + b
        2. 损失：loss  = loss_fn(y_hat, y)     # nn.MSELoss()
        3. 梯度：loss.backward()               # 自动求导，不再手写 dw = X.T @ error / n
        4. 更新：optimizer.step()              # SGD 按 lr 更新 w、b

核心公式（和 NumPy 版一致）：
    y_hat = X @ w + b
    L = 1/n * sum((y_hat - y) ** 2)        # nn.MSELoss 的定义，没有 1/2
    dw = 2/n * X.T @ (y_hat - y)           # 注意：比 NumPy 版的梯度多一个 2
    db = 2/n * sum(y_hat - y)

学习率的说明：
    NumPy 版损失带 1/2（L = 1/(2n) * sum(...)），梯度少一个 2。
    PyTorch 的 nn.MSELoss 不带 1/2，梯度是 NumPy 版的 2 倍，
    所以这里学习率取一半（5e-5），训练结果就和 NumPy 版（lr=1e-4）一致。

运行（在 01-basics 目录下）：
    ..\\.venv\\Scripts\\python.exe 07_linear_regression_torch.py

实测输出（lr=5e-5, epochs=1000）：
    autograd 梯度： dw = -20400.0
    手写公式：     dw = -20400.0

    预测 100 平方米房价： 199.98980712890625
    权重： 1.9996246099472046
    偏置： 0.027339227497577667

    和 NumPy 版结果一致：预测 199.98981、权重 1.99962476、偏置 0.02733862
    （小数末位差异只是 float32 和 float64 的精度差别）。

观察：
    这次没有手写任何一行梯度公式，dw = -20400 是 loss.backward() 自己算出来的，
    和手写公式算出来的一模一样 —— 自动求导做的就是 04_linear_regression.py 里那件事，
    只不过它对任意复杂的计算图都能自动套链式法则。
"""

import torch
import torch.nn as nn


def main():
    # 训练数据：面积（平方米） -> 房价（万元）
    # 形状必须是二维 (样本数, 特征数)，nn.Linear 要求最后一维是特征数
    X = torch.tensor([[50.0], [60.0], [70.0], [80.0], [90.0]])
    y = torch.tensor([[100.0], [120.0], [140.0], [160.0], [180.0]])

    # 1. 模型：一个输入特征、一个输出，内部就两个参数 w 和 b
    model = nn.Linear(1, 1)

    # nn.Linear 默认随机初始化；这里手动清零，和 NumPy 版初始 w=0、b=0 保持一致
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    # 2. 损失函数、优化器
    loss_fn = nn.MSELoss()  # 均方误差：mean((y_hat - y) ** 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=5e-5)

    # ---------- 先验证一次：自动求导算出的梯度 = 手写公式 ----------
    y_pred = model(X)               # (5, 1)
    loss = loss_fn(y_pred, y)       # 标量
    loss.backward()                 # 从 loss 往回算梯度，结果存在 model.weight.grad / bias.grad

    n = X.shape[0]
    error = y_pred - y
    dw_manual = 2 / n * (X.T @ error).item()   # 和 NumPy 版的 dw 差一个 2（因为 MSE 不带 1/2）
    print("autograd 梯度： dw =", model.weight.grad.item())
    print("手写公式：     dw =", dw_manual)
    print()

    # 清空梯度，开始正式训练
    optimizer.zero_grad()

    # ---------- 训练循环 ----------
    for epoch in range(1000):
        y_pred = model(X)                    # 1. 前向：预测
        loss = loss_fn(y_pred, y)            # 2. 计算损失
        optimizer.zero_grad()                # 清掉上一步残留的梯度（PyTorch 默认会累加）
        loss.backward()                      # 3. 反向：自动求梯度
        optimizer.step()                     # 4. 更新：w -= lr * grad

    # ---------- 预测 ----------
    with torch.no_grad():                    # 预测不需要计算图
        pred = model(torch.tensor([[100.0]]))

    print("预测 100 平方米房价：", pred.item())
    print("权重：", model.weight.item())
    print("偏置：", model.bias.item())


if __name__ == "__main__":
    main()
