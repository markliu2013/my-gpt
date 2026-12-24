r"""
第三步：找出逻辑回归在验证集上预测错的图片，并分析失败原因。

流程：
1. 重训 01 里的逻辑回归（同样的 seed=42，验证准确率应仍是 92.28%）
2. 用 Softmax 概率找出预测错误的样本，画前 12 张到 outputs/misclassified.png
3. 打印混淆矩阵和错例置信度，判断是"题难"还是"模型弱"
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
OUT_IMG = ROOT / "outputs" / "misclassified.png"

# 1. 读数据，划分和归一化与 01 完全一致
df = pd.read_csv(DATA_PATH)
labels = df.iloc[:, 0].values.astype("int64")
pixels = df.iloc[:, 1:].values.astype("float32") / 255.0

X = torch.from_numpy(pixels)
y = torch.from_numpy(labels)
train_X, train_y = X[:36000], y[:36000]
test_X, test_y = X[36000:], y[36000:]

train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=64, shuffle=True)


# 2. 与 01 相同的模型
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

# 3. 重训 10 个 epoch
for epoch in range(10):
    total_loss = 0.0

    for images, labels_batch in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.4f}")

# 4. 预测：先取 softmax 概率，再找错例
model.eval()

with torch.no_grad():
    logits = model(test_X)                         # (6000, 10)
    probs = torch.softmax(logits, dim=1)           # 每个类别的概率
    preds = probs.argmax(dim=1)                    # 概率最大的类别
    wrong = (preds != test_y).nonzero(as_tuple=True)[0]

accuracy = (preds == test_y).float().mean().item()
print(f"验证准确率: {accuracy * 100:.2f}%")
print(f"错例数量: {len(wrong)} / {len(test_y)}")

# 5. 把前 12 个错例画出来，标题写 真实 -> 预测 (预测类别的概率)
fig, axes = plt.subplots(2, 6, figsize=(11, 4.5))

for ax, idx in zip(axes.flat, wrong[:12]):
    ax.imshow(test_X[idx].view(28, 28), cmap="gray")
    ax.set_title(f"{test_y[idx].item()} -> {preds[idx].item()}  ({probs[idx, preds[idx]]:.2f})", fontsize=8)
    ax.axis("off")

fig.suptitle("Misclassified validation samples", fontsize=10)
OUT_IMG.parent.mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig(OUT_IMG, dpi=150)
print(f"已保存错例图: {OUT_IMG}")

# 6. 混淆矩阵：行 = 真实标签，列 = 预测标签
cm = pd.crosstab(
    pd.Series(test_y.numpy(), name="true"),
    pd.Series(preds.numpy(), name="pred"),
)
print("混淆矩阵（行=真实，列=预测）:")
print(cm)

# 7. 错例置信度：模型在"错误类别"上给出的概率
conf = probs[wrong, preds[wrong]]
print(f"错例置信度中位数: {conf.median():.2f}，置信度 > 0.9 的占 {(conf > 0.9).float().mean() * 100:.1f}%")

# 最常见的 5 种混淆对（真实 -> 预测）
mistakes = pd.DataFrame({"true": test_y.numpy(), "pred": preds.numpy()})
mistakes = mistakes[mistakes["true"] != mistakes["pred"]]
print("最常见的 5 种混淆（true -> pred）:")
print(mistakes.value_counts().head(5))
