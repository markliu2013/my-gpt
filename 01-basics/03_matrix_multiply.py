"""
实验：矩阵乘法

学习目标：
1. 理解矩阵乘法 = 批量点积
2. 理解形状规则：(m, n) @ (n, p) = (m, p)
3. 区分逐元素相乘 * 与矩阵乘法 @ / torch.matmul
"""

import torch


# 1. 两个 2×2 矩阵
A = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0]])
B = torch.tensor([[5.0, 6.0],
                  [7.0, 8.0]])

print("=== 形状 ===")
print("A =", A, " shape =", A.shape)
print("B =", B, " shape =", B.shape)


# 2. 逐元素相乘：对应位置直接相乘
print("\n=== 逐元素相乘 * ===")
print("A * B =", A * B)


# 3. 手动计算矩阵乘法
# 结果的第 i 行第 j 列 = A 的第 i 行 · B 的第 j 列
c00 = torch.dot(A[0], B[:, 0])
c01 = torch.dot(A[0], B[:, 1])
c10 = torch.dot(A[1], B[:, 0])
c11 = torch.dot(A[1], B[:, 1])
manual = torch.stack([
    torch.stack([c00, c01]),
    torch.stack([c10, c11]),
])

print("\n=== 手动计算（批量点积）===")
print("C[0][0] = A[0] · B[:,0] =", c00)
print("C[0][1] = A[0] · B[:,1] =", c01)
print("C[1][0] = A[1] · B[:,0] =", c10)
print("C[1][1] = A[1] · B[:,1] =", c11)
print("手动拼出的矩阵 =", manual)


# 4. PyTorch 的矩阵乘法
C = A @ B
print("\n=== PyTorch 矩阵乘法 ===")
print("A @ B =", C)
print("C shape =", C.shape)
print("与手动结果一致：", torch.allclose(manual, C))
print("torch.matmul(A, B) =", torch.matmul(A, B))


# 5. 形状规则：(m, n) @ (n, p) = (m, p)
X = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])  # (2, 3)
Y = torch.tensor([[1.0],
                  [2.0],
                  [3.0]])            # (3, 1)
XY = X @ Y
print("\n=== 形状规则 ===")
print("X shape =", X.shape, " Y shape =", Y.shape)
print("X @ Y =", XY, " shape =", XY.shape)
