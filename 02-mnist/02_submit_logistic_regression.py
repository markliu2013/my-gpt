r"""
第一步（提交版）：用多分类逻辑回归训练 MNIST，并生成 Kaggle 提交文件。

流程：
1. 用 data/train.csv（42,000 条，带标签）训练 01 里同样的逻辑回归模型
2. 用 data/test.csv（28,000 条，无标签）预测数字
3. 生成 outputs/submission_logistic_regression.csv，列名 ImageId,Label
   数据读取和提交文件的读写在 common.py，本文件只保留模型和训练。

可直接上传 Kaggle 的 Digit Recognizer 比赛。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import load_test_data, load_train_data, predict, save_submission

torch.manual_seed(42)

# 1. 读取训练数据（带 label 列）和测试数据（没有 label 列），见 common.py
X_train, y_train = load_train_data()
X_test = load_test_data()

print(f"训练集: {tuple(X_train.shape)}, 测试集: {tuple(X_test.shape)}")

# 提交要用全部 42,000 条训练数据（验证准确率已在 01 脚本中确认过：92.28%）
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)


# 2. 定义逻辑回归模型（与 01 完全相同）
class LogisticRegression(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x)


model = LogisticRegression()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 3. 训练
epochs = 10

for epoch in range(epochs):
    total_loss = 0.0

    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")

# 4. 预测测试集并写出 Kaggle 提交文件（见 common.py）
predictions = predict(model, X_test)
save_submission(predictions, "submission_logistic_regression.csv")
