import torch
import torch.nn as nn


class TinyModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.W = nn.Linear(vocab_size, vocab_size, bias=False)

    def forward(self, x):
        x = nn.functional.one_hot(
            x, num_classes=self.W.in_features
        ).float()
        return self.W(x)


# 加载模型
checkpoint = torch.load(
    "tiny-model.pt",
    map_location="cpu",
    weights_only=True
)

vocab = checkpoint["vocab"]
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}

model = TinyModel(len(vocab))
model.load_state_dict(checkpoint["model"])
model.eval()


# 预测下一个字
def predict(ch):
    x = torch.tensor([stoi[ch]])

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)

    index = probs.argmax(dim=-1).item()
    return itos[index]


for ch in vocab[:-1]:
    print(f"{ch} -> {predict(ch)}")
