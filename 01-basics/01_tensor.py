"""
实验：Tensor 基础与形状

学习目标：
1. 区分 Python 普通数字和 Tensor
2. 认识标量（0 维）、向量（1 维）、矩阵（2 维）Tensor
3. 理解 shape、ndim、dtype 的含义
4. 观察 Tensor 的逐元素运算
"""

import torch


# 1. Python 普通数字
a = 2
print("=== Python 普通数字 ===")
print("a =", a, " 类型 =", type(a))


# 2. 标量 Tensor：0 维，只有一个数
s = torch.tensor(2.0)
print("\n=== 标量 Tensor（0 维）===")
print("s =", s)
print("shape =", s.shape, " ndim =", s.ndim, " dtype =", s.dtype)
print("取出 Python 数字：s.item() =", s.item())


# 3. 向量 Tensor：1 维，一串有顺序的数
v = torch.tensor([1.0, 2.0, 3.0])
print("\n=== 向量 Tensor（1 维）===")
print("v =", v)
print("shape =", v.shape, " ndim =", v.ndim, " dtype =", v.dtype)


# 4. 矩阵 Tensor：2 维，行 × 列
m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("\n=== 矩阵 Tensor（2 维）===")
print("m =", m)
print("shape =", m.shape, " ndim =", m.ndim, " dtype =", m.dtype)


# 5. 逐元素运算：形状相同的 Tensor，对应位置相加 / 相乘
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([10.0, 20.0, 30.0])
print("\n=== 逐元素运算 ===")
print("x =", x)
print("y =", y)
print("x + y =", x + y)
print("x * y =", x * y)
