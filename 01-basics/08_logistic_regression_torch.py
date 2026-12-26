"""
05 逻辑回归（Logistic Regression）—— PyTorch 版

对照 05_logistic_regression.py（纯 NumPy 手写版）：
    结构和 07_linear_regression_torch.py 完全一样，只改两处：
        1. 预测时多一步 Sigmoid：y_hat = torch.sigmoid(model(X))
        2. 损失从 nn.MSELoss() 换成 nn.BCELoss()（二元交叉熵）

    其余（zero_grad -> backward -> step）和线性回归一模一样。
    这就是 PyTorch 的好处：换模型、换损失，训练循环不用改。

核心公式：
    z     = X @ w + b
    y_hat = sigmoid(z) = 1 / (1 + exp(-z))
    L     = -1/n * sum( y*log(y_hat) + (1-y)*log(1-y_hat) )     # nn.BCELoss()
    predict_proba(X) -> 概率；predict(X) -> 概率 >= 0.5 判为 1

说明：
    - nn.BCELoss 要求输入已经是 0~1 的概率，所以要先自己过 sigmoid。
    - 实际工程里更常用 nn.BCEWithLogitsLoss()：它把 sigmoid 和 BCE 合并成一步，
      数值更稳定（概率非常接近 0 或 1 时 log 不会溢出成 inf / nan）。
    - 想让概率更极端可以把 epochs 改成 10000（用 BCEWithLogitsLoss 更稳）。

运行（在 01-basics 目录下）：
    ..\\.venv\\Scripts\\python.exe 08_logistic_regression_torch.py

实测输出（lr=0.1, epochs=1000）：
    预测概率：
    [0.01269063 0.04601186 0.15324348 0.4044353  0.7181591  0.905314
     0.97288245 0.99262637]
    预测结果： [0 0 0 0 1 1 1 1]
    学习 4.5 小时： 0.5681151747703552
    权重： 1.3223669528961182
    偏置： -5.676486015319824

    和 NumPy 版结果一致（w ≈ 1.322、b ≈ -5.676，4.5 小时概率 0.5681）。
    因为交叉熵没有多出来的系数 2，这里学习率不用减半，直接沿用 lr=0.1。
"""

import torch
import torch.nn as nn


def main():
    # 学习时间（小时） -> 是否通过考试（0=不通过，1=通过）
    X = torch.tensor([[1.0], [2.0], [3.0], [4.0],
                      [5.0], [6.0], [7.0], [8.0]])
    y = torch.tensor([[0.0], [0.0], [0.0], [0.0],
                      [1.0], [1.0], [1.0], [1.0]])

    # 模型：线性层 z = X @ w + b（sigmoid 不放进模型，预测时手动加，步骤更清楚）
    model = nn.Linear(1, 1)
    with torch.no_grad():                   # 和 NumPy 版一致：w=0、b=0 初始化
        model.weight.zero_()
        model.bias.zero_()

    loss_fn = nn.BCELoss()                  # 二元交叉熵，输入必须是概率
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # ---------- 训练循环 ----------
    for epoch in range(1000):
        z = model(X)                        # 1. 线性计算
        y_hat = torch.sigmoid(z)            # 2. 变成概率
        loss = loss_fn(y_hat, y)            # 3. 交叉熵损失
        optimizer.zero_grad()
        loss.backward()                     # 4. 自动求导
        optimizer.step()                    # 5. 更新参数

    # ---------- 预测 ----------
    with torch.no_grad():
        proba = torch.sigmoid(model(X))                 # 8 个样本的概率
        pred = (proba >= 0.5).long()                    # 概率 >= 0.5 判为 1
        new_proba = torch.sigmoid(model(torch.tensor([[4.5]])))  # 学习 4.5 小时

    print("预测概率：")
    print(proba.squeeze().numpy())
    print("预测结果：", pred.squeeze().numpy())
    print("学习 4.5 小时：", new_proba.item())
    print("权重：", model.weight.item())
    print("偏置：", model.bias.item())


if __name__ == "__main__":
    main()
