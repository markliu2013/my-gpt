import torch

# 创建一个变量 x，允许 PyTorch 自动计算梯度
x = torch.tensor(2.0, requires_grad=True)

# 构建一个数学计算过程
y = x ** 2 + 3 * x + 1

# 自动计算梯度
y.backward()

print("x =", x.item())
print("y =", y.item())
print("gradient =", x.grad.item())
