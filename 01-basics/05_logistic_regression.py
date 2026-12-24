"""
02 逻辑回归（Logistic Regression）—— 最简版，只用 NumPy

和线性回归保持同一套结构，只改两处：
    1. 在线性计算 z = X @ w + b 之后加一个 Sigmoid：y_hat = sigmoid(z)
    2. 损失函数从均方误差换成交叉熵：
           L = -1/n * sum( y*log(y_hat) + (1-y)*log(1-y_hat) )
       交叉熵和 Sigmoid 组合后求导，梯度恰好又变成：
           dw = X.T @ (y_hat - y) / n
           db = sum(y_hat - y) / n
       所以 fit() 里算梯度、更新参数的代码和线性回归一模一样。

核心公式：
    z     = X @ w + b
    y_hat = 1 / (1 + exp(-z))      # 任意实数 -> 0~1 的概率
    predict_proba(X)               # 输出概率
    predict(X)                     # 概率 >= 0.5 判为 1，否则为 0

说明：
    - 二分类，批量梯度下降（BGD）。
    - 注意这里的梯度是交叉熵损失的梯度，不是均方误差 + Sigmoid 的梯度
      （后者会出现梯度消失、非凸等问题，所以分类不用 MSE）。

运行（在 01-basics 目录下）：
    ..\\.venv\\Scripts\\python.exe 05_logistic_regression.py

实测（lr=0.1, epochs=1000）：
    预测概率：
    [0.01269063 0.04601185 0.15324345 0.40443526 0.71815913 0.90531398
     0.97288246 0.99262641]
    预测结果： [0 0 0 0 1 1 1 1]
    学习 4.5 小时： [0.56811514]
    训练后 w ≈ 1.322，b ≈ -5.676，决策边界 x = -b/w ≈ 4.29 小时。

观察：
    8 个样本全部预测正确，但概率还没有被拉得很极端
    （4 小时 0.40，5 小时 0.72）。因为 1000 次迭代还没把 w 推得足够大。
    把 epochs 改成 10000 后：w ≈ 3.18，b ≈ -14.16，
    概率变成 [0.0000 0.0004 0.0097 0.1902 0.8492 0.9926 0.9997 1.0000]，
    4.5 小时 = 0.535，分界线更陡、更自信。
"""

import numpy as np


class LogisticRegression:

    def __init__(self, learning_rate=0.1, epochs=1000):
        self.learning_rate = learning_rate  # 学习率
        self.epochs = epochs                # 训练次数
        self.weights = None                 # 权重
        self.bias = 0                       # 偏置

    def sigmoid(self, z):
        # 将任意数值转换为 0~1 之间的概率
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        # 线性计算
        z = X @ self.weights + self.bias

        # 转换为概率
        return self.sigmoid(z)

    def predict(self, X):
        # 概率 >= 0.5，预测为 1，否则为 0
        return (self.predict_proba(X) >= 0.5).astype(int)

    def fit(self, X, y):
        # 初始化参数
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # 开始训练
        for _ in range(self.epochs):

            # 1. 预测概率
            y_pred = self.predict_proba(X)

            # 2. 计算误差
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
    # 学习时间（小时）
    X = np.array([
        [1], [2], [3], [4],
        [5], [6], [7], [8]
    ])

    # 是否通过考试：0=不通过，1=通过
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    # 创建模型并训练
    model = LogisticRegression(
        learning_rate=0.1,
        epochs=1000
    )

    model.fit(X, y)

    # 预测概率
    print("预测概率：")
    print(model.predict_proba(X))

    # 预测分类
    print("预测结果：")
    print(model.predict(X))

    # 预测一个新样本
    print("学习 4.5 小时：")
    print(model.predict_proba(np.array([[4.5]])))
