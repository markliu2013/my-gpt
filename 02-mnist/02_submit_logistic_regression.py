r"""
第一步（提交版）：用多分类逻辑回归训练 MNIST，并生成 Kaggle 提交文件。

流程：
1. 用 data/train.csv（42,000 条，带标签）训练 01 里同样的逻辑回归模型
2. 用 data/test.csv（28,000 条，无标签）预测数字
3. 生成 outputs/submission_logistic_regression.csv，列名 ImageId,Label

可直接上传 Kaggle 的 Digit Recognizer 比赛。
"""

from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
OUTPUT_PATH = ROOT / "outputs" / "submission_logistic_regression.csv"

# 1. 读取训练数据（带 label 列）和测试数据（没有 label 列）
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = torch.from_numpy((train_df.iloc[:, 1:].values / 255.0).astype("float32"))
y_train = torch.from_numpy(train_df.iloc[:, 0].values.astype("int64"))
X_test = torch.from_numpy((test_df.values / 255.0).astype("float32"))

print(f"训练集: {tuple(X_train.shape)}, 测试集: {tuple(X_test.shape)}")

# 提交要用全部 42,000 条训练数据（验证准确率已在 01 脚本中确认过：92.28%）
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)


# 2. 定义逻辑回归模型（与 01 完全相同）
class LogisticRegression(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        x = x.view(-1, 784)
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

# 4. 预测测试集
model.eval()

with torch.no_grad():
    logits = model(X_test)                  # (28000, 10) 每个数字的得分
    predictions = logits.argmax(dim=1)      # (28000,) 取得分最大的类别

# 5. 写出 Kaggle 提交文件：ImageId 从 1 开始
submission = pd.DataFrame({
    "ImageId": range(1, len(predictions) + 1),
    "Label": predictions.numpy(),
})

OUTPUT_PATH.parent.mkdir(exist_ok=True)
submission.to_csv(OUTPUT_PATH, index=False)

print(f"已写入: {OUTPUT_PATH}")
print(f"行数: {len(submission)}")
print(submission.head())
print("预测分布:")
print(submission["Label"].value_counts().sort_index().to_dict())
