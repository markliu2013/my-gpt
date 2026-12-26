# 49 个参数的语言模型，从 PyTorch 到 GGUF

> 只用一句话训练一个预测下一个字的模型，再把它打包成 Ollama 和 LM Studio 都能直接运行的 `.gguf`。

- GitHub：<https://github.com/markliu2013/my-gpt>
- Hugging Face：<https://huggingface.co/markliu2013/my-gpt>

---

## 一、目标：预测下一个字

不用 Attention、不用 Transformer、不用可学习的 Embedding。语料只有一句话：

```text
我喜欢机器学习
```

把每个汉字当成一个 Token，词表共 7 个字（`vocab = sorted(set(text))`，顺序为 `习 喜 器 学 我 机 欢`）。答案就在原文的下一个位置，所以训练数据可以自动构造：

```python
x = [0, 1, 2, 3, 4, 5]   # 我 喜 欢 机 器 学
y = [1, 2, 3, 4, 5, 6]   # 喜 欢 机 器 学 习
```

模型只有一个矩阵：

```
W ∈ R^(7×7)
logits = one_hot(x) @ W^T
P(y|x) = Softmax(logits)
Loss = CrossEntropy(logits, y)
```

参数总量 7 × 7 = **49 个数字**。

---

## 二、训练并保存模型

```python
import torch
import torch.nn as nn

text = "我喜欢机器学习"
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}

x = torch.tensor([stoi[ch] for ch in text[:-1]], dtype=torch.long)
y = torch.tensor([stoi[ch] for ch in text[1:]], dtype=torch.long)

class TinyModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.W = nn.Linear(vocab_size, vocab_size, bias=False)

    def forward(self, x):
        x = nn.functional.one_hot(x, num_classes=self.W.in_features).float()
        return self.W(x)

model = TinyModel(len(vocab))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

for step in range(1000):
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"step={step}, loss={loss.item():.4f}")

torch.save({"model": model.state_dict(), "vocab": vocab}, "tiny-model.pt")
```

实测 loss 从 `2.0294` 降到 `0.0044`。训练完后，6 个在输入里出现过的字，预测下一个字的概率都在 **0.996** 左右：

| 输入 | 我 | 喜 | 欢 | 机 | 器 | 学 |
|---|---|---|---|---|---|---|
| 预测 | 喜 | 欢 | 机 | 器 | 学 | 习 |
| 概率 | 0.9964 | 0.9959 | 0.9961 | 0.9960 | 0.9959 | 0.9960 |

「习」只出现在答案里、从未出现在输入里，所以对应的那一行没被训练，预测是随机的（最大概率 0.1688，接近 1/7）。

`.pt` 文件里保存了两样东西：**模型参数（state_dict）和词表 vocab**。另一个 `predict.py` 只需重新定义 `TinyModel`、加载这两样，就能独立预测。

---

## 三、把 pt 翻译成 GGUF

`.pt` 只有 PyTorch 能读；GGUF 是 llama.cpp 的推理格式，一个文件 = 元数据（架构、超参、词表）+ 张量（权重）。标准的 pt → GGUF 路线是先把模型转成 Hugging Face 目录结构，再用 `convert_hf_to_gguf.py`。我们这个模型结构太简单，直接用 `gguf` 库手写。

### 3.1 用 GPT-2 的壳装下 49 个参数

我们的模型本质是一个 0 层 GPT-2：

```
hidden = token_embd[x] = one_hot(x)
logits = hidden @ output.weight.T = W[x]
```

具体做两点适配：

**① 补一层全 0 的「恒等 block」。** 写 `block_count = 1`，attention 和 FFN 的输出权重全为 0、norm 的 weight 为 1 —— 残差连接 `h = h + 0`，输出保持原样，同时满足 llama.cpp 对模型层数的要求。

**② 隐藏维度取 16。** ggml 要求 F32 张量的行字节数是 16 的倍数，7 × 4 = 28 字节不对齐，所以把 one-hot 从 7 维填充到 16 维（前 7 列单位阵，后 9 列全 0）。

### 3.2 张量对照表

| GPT-2 张量 | 写入内容 | 说明 |
|---|---|---|
| `token_embd.weight` | 7×16：前 7 列单位阵，后 9 列 0 | 查表得到 padded one-hot |
| `position_embd.weight` | 8×16 全 0 | 模型不看位置 |
| `blk.0.*`（11 个张量） | 输出权重全 0，norm 的 weight 为 1、bias 为 0 | 恒等 block |
| `output_norm.weight / bias` | 全 1 / 全 0.1 | 见下 |
| `output.weight` | 7×16 的矩阵 X^T | 见下 |
| 词表 | 7 个汉字的 byte-level 写法 + 14 条 merges | GPT-2 的 tokenizer 规则 |

**输出层不能直接写 W。** llama.cpp 的 GPT-2 在输出前会做一次 LayerNorm：

```
v_x = LayerNorm(token_embd[x]) * gamma + beta
logits = v_x @ output.weight.T
```

取 gamma = 1、beta = 0.1，把 7 个输入得到的向量拼成矩阵 V（7×16），然后解线性方程：

```python
E = torch.zeros(7, 16); E[:, :7] = torch.eye(7)
V = F.layer_norm(E, (16,), torch.ones(16), torch.full((16,), 0.1), eps=1e-5)
X = V.T @ torch.linalg.solve(V @ V.T, W)      # (16×7) 使 V @ X = W
O = X.T.contiguous()                          # 写成 output.weight，形状 (7, 16)
```

`V @ X` 与 W 的最大误差约 `1.9e-6`，也就是说 llama.cpp 算出的 logits 和 PyTorch 一致。最后 7 个汉字要转成 GPT-2 的 byte-level token（每个汉字是 3 个 UTF-8 字节，对应 3 个字符），并生成 14 条 BPE merge 规则把它们合并成单个 token。EOS 指向「习」（id 0），生成到句尾自然停止。

完整的导出脚本是 `export_gguf.py`，运行：

```cmd
..\.venv\Scripts\python.exe export_gguf.py
```

生成的 `tiny-model.gguf` 约 16.7 KB。

---

## 四、运行

### Ollama

```cmd
ollama create tiny-bigram -f Modelfile
ollama run tiny-bigram "我"
```

```text
我 -> 喜欢机器学习
喜 -> 欢机器学习
欢 -> 机器学习
机 -> 器学习
器 -> 学习
学 -> 习
我喜欢 -> 机器学习
```

### LM Studio

把 `tiny-model.gguf` 放进 LM Studio 的 models 目录（如 `~\.lmstudio\models\markliu2013\my-gpt\`），界面里直接加载即可。等价命令行验证：

```cmd
"%USERPROFILE%\.lmstudio\extensions\backends\llama.cpp-win-x86_64-avx2-2.89.0\llama-server.exe" ^
  -m tiny-model.gguf --port 18099 -c 8 --no-webui
```

两个运行时输出一致 —— GGUF 只是换了执行方式，权重还是那 49 个数。

---

## 五、上传 Hugging Face

`upload_hf.py` 只做四步：检查 `README.md` 和 `tiny-model.gguf` 是否存在 → 取 token（`HF_TOKEN` 或 `hf auth login` 缓存）并 `whoami` → `create_repo(exist_ok=True)` 后逐个 `upload_file` → `list_repo_files` 校验。

```cmd
..\.venv\Scripts\python.exe upload_hf.py --dry-run   # 只检查，不上传
..\.venv\Scripts\python.exe upload_hf.py             # 上传
```

仓库只放 README.md 和 tiny-model.gguf 两个文件，训练/导出脚本留在本地。

- GitHub：<https://github.com/markliu2013/my-gpt>
- Hugging Face：<https://huggingface.co/markliu2013/my-gpt>

---

## 六、局限与下一步

这个模型只看当前一个字。语料换成「我喜欢机器学习 / 我喜欢人工智能」时，输入「欢」它不知道该预测「机」还是「人」。

下一步路线：

1. **上下文**：同时看前面多个字，而不是只看最后一个；
2. **Embedding**：把离散 Token 变成可学习的向量；
3. **Attention**：让模型自己决定关注哪些位置；
4. **Transformer**：把 Attention、MLP、残差、归一化组合起来。

打包 GGUF 的思路是相通的：搞清楚架构的张量命名、形状和布局，再补上词表和对齐。看懂这 49 个参数的映射，再去看 `convert_hf_to_gguf.py` 就不神秘了。

---

*代码与模型：<https://github.com/markliu2013/my-gpt> / <https://huggingface.co/markliu2013/my-gpt>（MIT 协议）*
