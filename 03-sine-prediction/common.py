r"""
03-sine-prediction 公共数据：滑窗正弦波数据集。

每个样本是某条正弦波上连续 K+1 个采样点：
    输入 X = [sin(φ + 0ω), sin(φ + 1ω), ..., sin(φ + (K-1)ω)]   最近 K 个历史值
    目标 y = sin(φ + Kω)                                          下一个点

每条波有自己的随机频率 ω 和初相 φ：
    ω ∈ [OMEGA_MIN, OMEGA_MAX] = [0.5, 2.0] 弧度/步（周期约 3.1 ~ 12.6 个点）
    φ ∈ [0, 2π)

为什么频率不固定：
    固定 ω 时正弦满足精确的线性递推
        sin(θ + ω) = 2cos(ω)·sin(θ) - sin(θ - ω)
    系数 2cos(ω) 是常数，线性模型拿最近 2 个点就能完全预测。
    但 ω 一变，2cos(ω) 跟着变（0.5 时 +1.755，2.0 时 -0.832，符号都反了），
    一组固定权重的线性模型就顾不过来了，必须从窗口里「读出」频率再外推。

约定（调参只改这里）：
    WINDOW      窗口长度 K
    TRAIN_SIZE  训练样本数
    TEST_SIZE   测试样本数

函数：
    make_windows(num_samples, seed) -> X, y
    load_data() -> X_train, y_train, X_test, y_test
"""

import math

import torch

WINDOW = 4
OMEGA_MIN = 0.5
OMEGA_MAX = 2.0
TRAIN_SIZE = 20000
TEST_SIZE = 2000


def make_windows(num_samples, seed):
    """生成 num_samples 条滑窗样本：X (n, WINDOW) float32，y (n,) float32。"""
    g = torch.Generator().manual_seed(seed)
    omega = OMEGA_MIN + (OMEGA_MAX - OMEGA_MIN) * torch.rand(num_samples, 1, generator=g)
    phi = 2 * math.pi * torch.rand(num_samples, 1, generator=g)
    t = torch.arange(WINDOW + 1, dtype=torch.float32)     # 0, 1, ..., K
    seq = torch.sin(phi + t * omega)                      # (n, K+1)
    return seq[:, :WINDOW], seq[:, WINDOW]


def load_data():
    """训练集和测试集用不同 seed 生成，互不重叠、结果可复现。"""
    X_train, y_train = make_windows(TRAIN_SIZE, seed=42)
    X_test, y_test = make_windows(TEST_SIZE, seed=43)
    return X_train, y_train, X_test, y_test
