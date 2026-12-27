# 03-sine-prediction — 正弦波预测

序列预测入门实验：线性回归 → MLP → 滑窗序列预测。

## 实验进度

| 脚本 | 任务 | 模型 | 测试集结果 |
|---|---|---|---|
| `01_linear_regression.py` | t → sin(t) | 线性回归（2 参数） | MSE 0.1873, R² 0.6120 |
| `02_mlp.py` | t → sin(t) | MLP 1→64→64→1, Tanh | MSE ≈1e-6, R² 1.00000 |
| `03_linear_regression_window.py` | 最近 4 点 → 下一点（变频率） | 最小二乘线性回归（5 参数） | MSE 0.1035, R² 0.7951 |
| `04_mlp_window.py` | 同上 | MLP 4→64→64→1, Tanh（4,545 参数） | MSE 0.000111, R² 0.99978 |
| `05_rnn_window.py` | 同上 | RNN(hidden=64) + Linear（4,353 参数） | MSE 0.000044, R² 0.99991 |
| `06_rnn_rollout.py` | 最近 20 步 → 下一点，再滚动外推 200 步（固定频率，手写版） | RNN(hidden=32) + Linear（1,153 参数） | 100 epochs 训练 Loss 0.007328（未固定 seed） |

`common.py`：滑窗数据集（K=4，ω ∈ [0.5, 2.0] rad/步，20,000 训练 / 2,000 测试，seed 42/43）。

## 约定

- 每个实验文件独立保存，头部写中文说明：目标、核心公式、运行命令、实测输出与分析
- 公共数据/函数放 `common.py`
- 运行（在本目录下）：`..\.venv\Scripts\python.exe 0x_xxx.py`
