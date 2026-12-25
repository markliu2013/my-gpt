import torch
import torch.nn as nn

# 1. 准备语料
text = "我喜欢机器学习"

# 2. 建立词表
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}

# 3. 构造训练数据
x = torch.tensor(
    [stoi[ch] for ch in text[:-1]],
    dtype=torch.long
)
y = torch.tensor(
    [stoi[ch] for ch in text[1:]],
    dtype=torch.long
)

# 4. 建立模型
class TinyModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.W = nn.Linear(vocab_size, vocab_size, bias=False)

    def forward(self, x):
        # Token ID 转成 One-Hot
        x = nn.functional.one_hot(
            x, num_classes=self.W.in_features
        ).float()

        # 输出预测分数
        return self.W(x)


model = TinyModel(len(vocab))

# 5. 定义优化器
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.05
)

# 6. 开始训练
for step in range(1000):
    logits = model(x)

    loss = nn.functional.cross_entropy(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"step={step}, loss={loss.item():.4f}")

# 7. 保存模型
torch.save({
    "model": model.state_dict(),
    "vocab": vocab
}, "tiny-model.pt")

print("模型训练完成！")
