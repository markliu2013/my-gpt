---
license: mit
---

# 19-bigram-matrix — 只有一个矩阵 W 的语言模型（V1）

> 今天只解决一个问题：**不用 GPT、不用 Attention、不用 Embedding，能不能训练一个模型预测下一个字？**
> 答案：能。只需要一个 $7 \times 7$ 的矩阵 $W$（49 个参数），外加一次 softmax 和一个交叉熵损失。
> **V1 目标**：把模型训练好并保存成文件，让另一个脚本可以独立加载、预测。

## 1. 确定训练语料

只使用一句话：`我喜欢机器学习`。每个汉字看成一个 Token（暂不用 UTF-8 字节编码）。

| Token | 我 | 喜 | 欢 | 机 | 器 | 学 | 习 |
|---|---|---|---|---|---|---|---|
| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |

> 注：代码里用 `vocab = sorted(set(text))` 建词表，按 Unicode 排序后顺序是 `习 喜 器 学 我 机 欢`，编号 0~6 是这 7 个字，不影响训练。

## 2. 构造训练数据

答案就在原文本的下一个位置（自监督学习），不需要人工标注：

```python
x = [0, 1, 2, 3, 4, 5]      # 我 喜 欢 机 器 学
y = [1, 2, 3, 4, 5, 6]      # 喜 欢 机 器 学 习
```

对应关系：`我 → 喜 → 欢 → 机 → 器 → 学 → 习`。模型只根据当前一个字符预测下一个字符。

## 3. 模型：一个线性层 = 一个矩阵

$$W \in \mathbb{R}^{7 \times 7}$$

$$scores = xW,\qquad P(y \mid x) = \text{Softmax}(xW)$$

- `nn.Linear(7, 7, bias=False)` 就是矩阵 $W$，没有偏置。
- `forward` 里先把 Token ID 用 `nn.functional.one_hot` 变成 7 维 one-hot 向量，再乘 $W$。
- one-hot 乘矩阵 = 取矩阵的一行：`one_hot(2) @ W == W[2]`。
- 参数总量：$7 \times 7 = 49$ 个数字。

## 4. 代码

目录下两个文件：

- `train.py`：建词表 → 构造 `x, y` → 训练 1000 步（AdamW，lr=0.05）→ 保存 `tiny-model.pt`
- `predict.py`：重新定义 `TinyModel` → 加载 `tiny-model.pt` → 对每个字预测下一个字

运行命令（在 `19-bigram-matrix` 目录下）：

```cmd
..\.venv\Scripts\python.exe train.py
..\.venv\Scripts\python.exe predict.py
```

`train.py` 核心部分：

```python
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

保存的 `tiny-model.pt` 里只有两样东西：**模型参数（`state_dict`）和词表 `vocab`**。

## 5. 实测输出

```text
step=0, loss=2.0294
step=100, loss=0.0479
step=200, loss=0.0205
step=300, loss=0.0129
step=400, loss=0.0094
step=500, loss=0.0075
step=600, loss=0.0063
step=700, loss=0.0055
step=800, loss=0.0048
step=900, loss=0.0044
模型训练完成！
```

`predict.py`：

```text
习 -> 机
喜 -> 欢
器 -> 学
学 -> 习
我 -> 喜
机 -> 器
```

全部 7 个字的预测概率（另跑一次性核对）：

| 输入 | 预测 | 最大概率 |
|---|---|---|
| 我 | 喜 | 0.9964 |
| 喜 | 欢 | 0.9959 |
| 欢 | 机 | 0.9961 |
| 机 | 器 | 0.9960 |
| 器 | 学 | 0.9959 |
| 学 | 习 | 0.9960 |
| 习 | 机 | 0.1688 |

## 6. 结果分析

1. **Loss 从 2.03 降到 0.0044**（随机乱猜约为 $\ln 7 \approx 1.946$），49 个参数就把这条规律学透了。
2. **W 自己长成了查找表**：6 个训练过的行，各自把目标字推到概率 0.996，其余接近 0。
3. **「习」的预测是随机的**：`习 -> 机` 概率只有 0.1688（接近 $1/7 \approx 0.143$）。
   因为训练样本里「习」只出现在答案 `y`，从没出现在输入 `x`，`W` 的第 0 行（sorted 后「习」是 0 号）一次都没参与训练，梯度恒为 0，保持随机初始化的值。没固定随机种子，所以每次运行「习 -> ?」都可能不同。
4. **`predict.py` 的循环 `for ch in vocab[:-1]` 跳过了最后一个字**。sorted 词表最后一个是「欢」，所以打印列表里没有 `欢 -> 机`；实际模型对「欢」的预测是正确的（概率 0.9961），把循环改成 `for ch in vocab:` 就能打印出来。

## 7. 把 tiny-model.pt 变成 GGUF，在 Ollama / LM Studio 里跑起来

`tiny-model.pt` 是 PyTorch 的训练检查点（`state_dict` + `vocab`），只有 PyTorch 能读。
**GGUF** 是 llama.cpp 的推理格式：一个文件 = 元数据（架构、超参、词表）+ 张量（权重）。
两者对权重的**命名和布局**不同，所以不能直接改名，需要「翻译」。

### 两条路线

| 路线 | 做法 | 适用 |
|---|---|---|
| ① 标准转换 | pt → HF 格式目录（`config.json` + `model.safetensors` + `tokenizer.json`）→ llama.cpp 官方 `convert_hf_to_gguf.py` → gguf | 有标准架构的大模型（本项目 `21-mini-gpt/` 就是这条） |
| ② 直接手写 | 用 `gguf` 库的 `GGUFWriter`，按 llama.cpp 的张量命名直接写 | 结构简单、能手工对齐标准架构的模型（`20-full-gpt/` 和本目录） |

本目录用路线 ②，文件是 `export_gguf.py`，产物 `tiny-model.gguf`（16.7 KB）。

### 我们的 49 参数模型怎么映射成 GPT-2

一个「只有一个矩阵 W」的模型，等价于**0 层的 GPT-2**（导出时补 1 层全 0 的恒等 block）：

```text
hidden = token_embd[x] = padded one-hot(x)   # 7 维真实 one-hot + 9 维 0 填充 = 16 维
logits = hidden @ output.weight.T = W[x]
```

| GPT-2 张量 | 我们写什么 | 说明 |
|---|---|---|
| `token_embd.weight` | $E_{7\times16}$：前 7 列是单位阵，后 9 列全 0 | 查表 = 16 维 padded one-hot |
| `position_embd.weight` | 全 0（8x16） | 模型不看位置 |
| `output_norm.weight / bias` | 1 / 0.1 | 见下面「坑 3」 |
| `output.weight` | $X^T$，$X$ 解 $VX=W$，形状 (7,16) | `nn.Linear` 的权重是 (out, in)，前向算 `one_hot @ W.T`，所以要转置 |
| `blk.0.*`（11 个张量） | 全 0（norm 的 weight 为 1） | 见下面「坑 1」 |
| 词表 | 7 个汉字的 **GPT-2 byte-level 写法** + 14 条 merges | 如「我」→ `æ\x88\x91` 的 3 个字符，并生成合并规则 |

### 踩过的 4 个坑

1. **0 层 GPT-2 会崩**。`block_count=0` 时 `ollama create` 里的 `llama-quantize` 直接退出（`0xc0000409`）。
   改成 1 层「恒等 block」：attention 和 FFN 的输出权重全 0，残差分支贡献 0，`h = h + 0` 还是原样。
2. **张量形状按 `nn.Linear` 的 (out, in) 写**。错误信息：
   `tensor 'blk.0.attn_qkv.weight' has wrong shape; expected 7, 21, got 21, 7`。
3. **llama.cpp 的 GPT-2 在输出前会做 LayerNorm**。hidden 从 padded one-hot 变成 $v_x = \text{LN}(e_x)$，
   要解 $VX=W$ 并令 `output.weight = X.T`，logits 才与 PyTorch 一致。
   最早 n_embd=7 时 $V$ 只有 6 维秩，解不出满秩的 W（最小二乘误差 2.73，argmax 全错），
   当时靠 `output_norm.bias = 0.1` 补回第 7 维；现在扩到 16 维后，多出来的 0 填充本身就是额外方向，
   $V$ 16 列满秩 7，`beta=0.1` 保留，误差 2e-6。
4. **n_embd 太小/不对齐，LM Studio 起不来**。报错 `exitCode=3221226505`（0xC0000409），
   日志里真正的错误是：
   `GGML_ASSERT(q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0) failed`。
   原因：F32 每行字节数 = `n_embd * 4`，7 维时是 28 字节，不是 16 的倍数；LM Studio 的 llama.cpp（2.89/2.90）会断言退出，
   而 Ollama 自带的版本不检查。解法：把 `N_EMBD` 设为 16，查表/输出矩阵补 0 填充到 16 维（多出来的维度对结果无影响）。
   实测 LM Studio 的 llama-server 2.89.0（avx2）和 2.90.0（vulkan）都能加载并输出 `我 -> 喜欢机器学习`。

### 运行命令（在 `19-bigram-matrix` 目录下）

```cmd
..\.venv\Scripts\python.exe export_gguf.py
ollama create tiny-bigram -f Modelfile
ollama run tiny-bigram "我"
```

LM Studio：把 `tiny-model.gguf` 放到 LM Studio 的 models 目录（例如 `~\.lmstudio\models\markliu2013\my-gpt\`），
在界面里加载即可；命令行等价验证：

```cmd
"%USERPROFILE%\.lmstudio\extensions\backends\llama.cpp-win-x86_64-avx2-2.89.0\llama-server.exe" -m tiny-model.gguf --port 18099 -c 8 --no-webui
```

### 实测输出

```text
我 -> 喜欢机器学习
喜 -> 欢机器学习
欢 -> 机器学习
机 -> 器学习
器 -> 学习
学 -> 习
习 -> 机器学习        （随机，top1 概率 0.169，与 PyTorch 的 0.1688 一致）
我喜欢 -> 机器学习
```

生成到「习」就停：模型没有专门的结束符，`Modelfile` 里把 EOS 指向「习」(id 0)，
刚好是一条句子的结尾；`temperature 0` + `num_predict 16` 让输出确定、够短。
结果与 `predict.py` 完全一致 —— GGUF 只是换了种执行方式，权重还是那 49 个数。

## 8. V1 的局限

语料换成两句：

```text
我喜欢机器学习
我喜欢人工智能
```

看到「我喜欢」时，下一个字可能是「机」，也可能是「人」。
模型只看**最后一个字**「欢」，无法区分这两种情况，W 的「欢」行只能给出一个折中的概率分布。

所以下一步：**让神经网络同时看到前面多个字符，而不是只看当前一个字符** —— 这就是上下文建模，也是 GPT 的起点。

## 9. 记住三件事

1. GPT 本质上是在做下一个 Token 预测。
2. 训练数据可以从普通文本自动构造（答案就在下一个位置）。
3. 模型通过降低交叉熵 Loss，不断调整自己的参数。

## 10. 上传到 Hugging Face

仓库：<https://huggingface.co/markliu2013/my-gpt>（文件直接放仓库根目录，不建子目录）

```cmd
..\.venv\Scripts\python.exe upload_hf.py --dry-run   # 只检查，不上传
..\.venv\Scripts\python.exe upload_hf.py             # 上传
```

- 只上传 2 个文件：`README.md`（模型卡，开头带 `license: mit`）、`tiny-model.gguf`（Ollama 可直接运行）。`tiny-model.pt` 和训练/导出脚本都留在本地，不上传。
- 登录：这台电脑已用 `..\.venv\Scripts\hf.exe auth login` 登录过（token 在 `~/.cache/huggingface/token`）；也可以 `set HF_TOKEN=hf_xxx`。
- 仓库不存在会自动创建（`create_repo(exist_ok=True)`）；每个文件一次 commit，失败重跑即可续传；最后用 `list_repo_files` 校验远端 2 个文件都在。

查看：<https://huggingface.co/markliu2013/my-gpt/tree/main>
