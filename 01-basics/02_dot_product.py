"""
实验：向量点积

学习目标：
1. 理解点积 = 逐元素相乘，再求和
2. 用具体数字观察点积如何反映两个向量的方向关系
3. 为后面 Attention 的相似度计算打基础
"""

import torch


# 1. 两个长度相同的一维向量
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print("=== 点积的手动计算 ===")
print("a =", a, " shape =", a.shape)
print("b =", b, " shape =", b.shape)
print("a * b（逐元素）=", a * b)
print("(a * b).sum() =", (a * b).sum())
print("torch.dot(a, b) =", torch.dot(a, b))
print("结果一致：", torch.allclose((a * b).sum(), torch.dot(a, b)))


# 2. 点积与方向的关系
# 点积为正：方向大致相同；为 0：互相垂直；为负：方向大致相反
x = torch.tensor([1.0, 2.0])
same_direction = torch.tensor([2.0, 4.0])
perpendicular = torch.tensor([-2.0, 1.0])
opposite_direction = torch.tensor([-1.0, -2.0])

print("\n=== 点积与方向 ===")
print("x =", x)
print("同方向向量 =", same_direction, " 点积 =", torch.dot(x, same_direction))
print("垂直向量   =", perpendicular, " 点积 =", torch.dot(x, perpendicular))
print("反方向向量 =", opposite_direction, " 点积 =", torch.dot(x, opposite_direction))
