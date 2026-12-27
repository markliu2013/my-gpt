r"""
02-mnist 公共函数：读取 MNIST 数据 + 生成 Kaggle 提交文件。

01 / 02 / 03 / 04 的脚本都从这里导入，不用每个文件重复写读 CSV、切分、写提交文件的代码。

数据读取：
    load_train_data()  读 data/train.csv → X (42000, 784) float32 0~1, y (42000,) int64
    split_train_val()  按前 train_size 条切出训练集 / 验证集
    load_test_data()   读 data/test.csv  → X (28000, 784) float32 0~1

提交结果：
    predict()          用训练好的模型对 X 分批前向，返回预测类别
    save_submission()  写成 outputs/<文件名>，列名 ImageId,Label（ImageId 从 1 开始）
"""

from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
OUTPUT_DIR = ROOT / "outputs"


def load_train_data():
    """读取 data/train.csv（42000 行：label + 784 个像素）。

    返回：
        X: (42000, 784) float32，像素已除以 255 归一化到 0~1
        y: (42000,) int64，标签 0~9
    """
    df = pd.read_csv(TRAIN_PATH)
    y = torch.from_numpy(df.iloc[:, 0].values.astype("int64"))
    X = torch.from_numpy((df.iloc[:, 1:].values / 255.0).astype("float32"))
    return X, y


def split_train_val(X, y, train_size=36000):
    """前 train_size 条作训练集，其余作验证集（默认 36,000 训练 + 6,000 验证）。"""
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:]


def load_test_data():
    """读取 data/test.csv（28000 行，没有 label 列）。

    返回 X: (28000, 784) float32，像素已除以 255 归一化到 0~1。
    """
    df = pd.read_csv(TEST_PATH)
    return torch.from_numpy((df.values / 255.0).astype("float32"))


def predict(model, X, batch_size=256):
    """用训练好的模型对 X 分批前向，返回每个样本的预测类别（0~9）。

    注意：X 的形状要和模型输入一致；CNN 需要先 view(-1, 1, 28, 28)。
    """
    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            logits = model(X[start:start + batch_size])
            predictions.append(logits.argmax(dim=1))

    return torch.cat(predictions)


def save_submission(predictions, filename):
    """把预测结果写成 Kaggle Digit Recognizer 提交文件：outputs/<filename>，列名 ImageId,Label。"""
    path = OUTPUT_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame({
        "ImageId": range(1, len(predictions) + 1),
        "Label": predictions.numpy(),
    })
    submission.to_csv(path, index=False)

    print(f"已写入: {path}")
    print(f"行数: {len(submission)}")
    print(submission.head())
    print("预测分布:")
    print(submission["Label"].value_counts().sort_index().to_dict())
    return submission
