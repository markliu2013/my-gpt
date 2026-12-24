"""
03 感知器（Perceptron）—— 一个简单的人工神经元

和逻辑回归对照着看：
    逻辑回归：z = X @ w + b -> sigmoid(z) -> 概率 -> 按 0.5 分类
    感知器：  z = X @ w + b -> step(z)    -> 直接分类 0 / 1

核心公式：
    z      = x1*w1 + x2*w2 + ... + bias
    output = step(z)                     # z > 0 输出 1，否则输出 0
    error  = label - output              # 只可能是 -1、0、1

更新规则（感知器学习规则）：
    wi += learning_rate * error * xi
    b  += learning_rate * error

和线性回归 / 逻辑回归的区别：
    - 不是先算整个数据集的梯度再更新一次，
      而是每看一个样本就立刻更新参数（在线更新，最原始的 SGD）。
    - 没有损失函数、没有求导：错分就朝让 z 更"正确"的方向推一步，
      分对了 error = 0，不更新。

说明：
    - 激活函数是阶跃函数 step_function（z > 0 为 1，否则为 0）。
    - 示例任务：AND 运算（只有两个输入都为 1 时输出 1）。
      AND 是线性可分的，单层感知器可以学会。

运行（在 01-basics 目录下）：
    ..\\.venv\\Scripts\\python.exe 06_perceptron.py

实测输出：
    weights: [0.1, 0.2]
    bias: -0.2
    1 AND 1 = 1
    0 AND 0 = 0
    1 AND 0 = 0
    0 AND 1 = 0

观察：
    逐轮跟踪参数（w, b）：
        第 1 轮：[0.0, 0.1], -0.1
        第 2 轮：[0.0, 0.1], -0.2
        第 3 轮：[0.1, 0.1], -0.2
        第 4 轮：[0.1, 0.2], -0.2   -> 4 个样本全部预测正确
        第 5~10 轮不再变化（分对时 error = 0，不更新）
    所以训练 10 轮是多余的，第 4 轮其实已经收敛。

    w = [0.1, 0.2]，b = -0.2，验证：z(1,1) = 0.1 > 0 -> 1，
    z(1,0) = -0.1 <= 0 -> 0，z(0,1) = 0 -> 0，z(0,0) = -0.2 -> 0。
    注意 step_function 用的是 z > 0，z 恰好等于 0 时输出 0。
"""


# 感知器：一个简单的人工神经元
class Perceptron:
    def __init__(self, input_num, activator):
        # 每个输入对应一个权重，初始值为 0
        self.weights = [0.0] * input_num
        # 偏置初始值为 0
        self.bias = 0.0
        # 保存激活函数
        self.activator = activator

    def predict(self, inputs):
        """根据输入和当前参数，计算预测结果"""
        # 计算加权求和：z = x1*w1 + x2*w2 + ... + bias
        z = sum(
            x * w for x, w in zip(inputs, self.weights)
        ) + self.bias
        # 通过激活函数，将计算结果转换为分类结果
        return self.activator(z)

    def train(self, inputs_list, labels, epochs, learning_rate):
        """使用训练数据调整权重和偏置"""
        for epoch in range(epochs):
            # 每一轮都遍历全部训练样本
            for inputs, label in zip(inputs_list, labels):
                # 1. 使用当前参数进行预测
                output = self.predict(inputs)
                # 2. 计算预测误差
                error = label - output
                # 3. 根据误差调整权重和偏置
                self.update_weights(inputs, error, learning_rate)

    def update_weights(self, inputs, error, learning_rate):
        """根据预测误差更新模型参数"""
        # 每个权重根据对应输入进行调整
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * error * inputs[i]
        # 偏置根据预测误差进行调整
        self.bias += learning_rate * error

    def __str__(self):
        return f"weights: {self.weights}\nbias: {self.bias}"


# ----------------------------
# 1. 定义激活函数
# ----------------------------
def step_function(z):
    """阶跃函数：大于 0 输出 1，否则输出 0"""
    return 1 if z > 0 else 0


# ----------------------------
# 2. 准备 AND 训练数据
# ----------------------------
def get_training_data():
    # 四组输入
    inputs_list = [
        [1, 1],
        [0, 0],
        [1, 0],
        [0, 1]
    ]
    # 每组输入对应的正确答案
    labels = [1, 0, 0, 0]
    return inputs_list, labels


# ----------------------------
# 3. 创建并训练感知器
# ----------------------------
def train_and_perceptron():
    # 创建一个具有两个输入的感知器
    perceptron = Perceptron(
        input_num=2,
        activator=step_function
    )
    # 获取训练数据
    inputs_list, labels = get_training_data()
    # 训练 10 轮，学习率为 0.1
    perceptron.train(
        inputs_list,
        labels,
        epochs=10,
        learning_rate=0.1
    )
    return perceptron


# ----------------------------
# 4. 运行程序并测试
# ----------------------------
if __name__ == "__main__":
    # 训练感知器
    and_perceptron = train_and_perceptron()

    # 打印训练得到的参数
    print(and_perceptron)

    # 测试 AND 运算
    test_inputs = [
        [1, 1],
        [0, 0],
        [1, 0],
        [0, 1]
    ]
    for inputs in test_inputs:
        result = and_perceptron.predict(inputs)
        print(f"{inputs[0]} AND {inputs[1]} = {result}")
