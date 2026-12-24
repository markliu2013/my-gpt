import pandas as pd
import matplotlib.pyplot as plt

# 设置要读取的图片行号（从 0 开始）
index = 4

# 读取训练数据
df = pd.read_csv("../data/train.csv")

# 获取图片标签
label = df.iloc[index, 0]

# 获取图片像素，并还原成 28×28 矩阵
image = df.iloc[index, 1:].values.reshape(28, 28)

# 显示图片
plt.imshow(image, cmap="gray")
plt.title(f"Index: {index}, Label: {label}")
plt.axis("off")
plt.show()

print(f"第 {index} 行图片，真实数字：{label}")
