"""
01 线性回归（Linear Regression）—— 最简版，只用 NumPy

目标：只保留线性回归最核心的四个部分：
    1. 预测：y_hat = X @ w + b
    2. 误差：error = y_hat - y
    3. 梯度：dw = X.T @ error / n，db = sum(error) / n
    4. 更新：w -= lr * dw，b -= lr * db

对应的损失函数（均方误差）：
    L = 1/(2n) * sum((y_hat - y) ** 2)
对 w、b 求导时 1/2 和平方的 2 抵消，所以梯度就是下面代码里的 dw、db。

说明：
    - 这里是批量梯度下降（BGD）：每一步都用全部样本计算梯度，再更新一次参数。
    - 还没有引入 SGD / Mini-batch SGD，先把原理看清。

运行（在 01-basics 目录下）：
    ..\\.venv\\Scripts\\python.exe 04_linear_regression.py

预期：
    训练数据是 y = 2x（面积 50~90 -> 房价 100~180），
    训练后权重应接近 2，偏置接近 0，预测 100 平方米约为 200 万元。

实测（lr=0.0001, epochs=1000）：
    [199.98981474]
    权重： [1.99962476]
    偏置： 0.027338620119783302

注意学习率：
    这里特征 x 在 50~90 之间，数值很大，所以学习率必须很小。
    实测 lr=0.001 时 loss 会震荡发散，最后变成 nan（梯度爆炸）。
    想用更大的学习率，先对特征做标准化 / 归一化。
"""

import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate  # 学习率
        self.epochs = epochs                # 训练次数
        self.weights = None                 # 权重
        self.bias = 0                       # 偏置

    def predict(self, X):
        # 线性回归公式：y = X * weights + bias
        return X @ self.weights + self.bias

    def fit(self, X, y):
        # 初始化参数
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # 开始训练
        for _ in range(self.epochs):

            # 1. 根据当前参数进行预测
            y_pred = self.predict(X)

            # 2. 计算预测误差
            error = y_pred - y

            # 3. 计算梯度
            dw = X.T @ error / n_samples
            db = np.sum(error) / n_samples

            # 4. 更新参数
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self


# -------------------------
# 使用示例
# -------------------------

if __name__ == "__main__":
    # 训练数据：面积（平方米）
    X = np.array([[50], [60], [70], [80], [90]])

    # 房价（万元）
    y = np.array([100, 120, 140, 160, 180])

    # 创建模型并训练
    model = LinearRegression(learning_rate=0.0001, epochs=1000)
    model.fit(X, y)

    # 预测
    print(model.predict(np.array([[100]])))

    print("权重：", model.weights)
    print("偏置：", model.bias)
