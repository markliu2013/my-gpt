# mini-gpt：从零训练并跑通大模型完整流程

目标：**不加载任何预训练权重**，手写一个小型 GPT，把大模型的完整生命周期跑一遍：

```
数据 → 训练 → 保存 → HF 格式 → GGUF → Ollama 加载运行 → 上传 Hugging Face Hub
```

模型刻意极小（约 14 万参数），语料刻意极小（845 字、40 组问答）。
这一阶段不追求「聪明」，只验证每一环都能走通；之后再放大语料和模型。

## 目录结构

```
21-mini-gpt/
├── data/
│   ├── conversations.txt   # 训练语料：40 组「问：/答：」对话
│   └── vocab.json          # 字符词表（train.py 自动生成，186 个 token）
├── config.py               # 全部超参数
├── tokenizer.py            # 字符级 Tokenizer（一字一 token）
├── dataset.py              # 编码语料 → 随机窗口 (x, y) batch
├── model.py                # 手写 LLaMA 简化版（见下）
├── train.py                # 训练循环 → checkpoint/mini-gpt.pt
├── generate.py             # PyTorch 侧验证生成
├── export/
│   └── export_hf.py        # checkpoint → HF 标准目录 output/hf/
├── third_party/
│   └── llama.cpp/          # 官方转换器（sparse clone，见「工具链」）
├── output/
│   ├── hf/                 # HF 格式：config.json + safetensors + tokenizer.json
│   └── mini-gpt.gguf       # 最终产物（f16，约 300 KB）
├── ollama/
│   └── Modelfile           # Ollama 加载配置
├── test_ollama.py          # 通过 HTTP API 测试 Ollama 里的模型
└── checkpoint/
    └── mini-gpt.pt         # PyTorch 权重
```

## 模型：为什么是「LLaMA 简化版」

和 04-char-gpt 的经典 GPT 相比只有三处差异，目的都是对齐 llama.cpp / Ollama
支持最好的 LLaMA 架构（经典 GPT-2 的分词是字节级 BPE，装不下「逐字中文」）：

| 经典 GPT (04) | 本模型 | 一句话理解 |
|---|---|---|
| LayerNorm | RMSNorm | 不减均值、无 bias，只按均方根缩放 |
| 可学习位置 Embedding | RoPE | 不给位置学向量，而是按位置把 Q/K 旋转一个角度 |
| GELU 两层 MLP | SwiGLU 三层 MLP | `down(silu(gate(x)) * up(x))`，gate 当阀门 |

其余完全相同：Pre-Norm + 残差的 Block × 2，因果多头注意力，
输出层与输入 Embedding 共享权重（weight tying）。

配置：`block_size=64, n_layer=2, n_head=2, n_embd=64, ffn_hidden=256` → **143,296 参数**。

## 完整流程

在**项目根目录**执行（venv：`..\..\.venv\Scripts\python.exe`，即 `E:\Work\my-gpt\.venv`）：

```bat
REM 1. 训练（同时生成词表 + checkpoint，约 35 秒）
python train.py

REM 2. PyTorch 侧验证生成
python generate.py --prompt "问：你叫什么名字？\n答：" --max-new 12 --top-k 1

REM 3. 导出成 HF 标准目录（内含对拍校验：手写模型 vs HF 模型 logits 误差 < 1e-4）
python export\export_hf.py

REM 4. HF → GGUF（用 llama.cpp 官方转换器，见「工具链」）
python third_party\llama.cpp\convert_hf_to_gguf.py output\hf --outfile output\mini-gpt.gguf --outtype f16

REM 5. 装进 Ollama 并测试
ollama create mini-gpt -f ollama\Modelfile
python test_ollama.py
```

## 训练结果（845 字语料）

```
step     0 | train 5.1349 | val 4.9622     ← 随机初始化，≈ ln(186)
step   100 | train 0.1081 | val 4.6732     ← 100 步内背下训练集
...
step  1999 | train 0.0480 | val 6.3883     ← 训练 loss → 0，验证 loss 发散
```

训练 loss 降到 0.05、验证 loss 反而上升——**过拟合 / 背书**，这正是本阶段要的现象
（参数字符比 143,296 : 845 ≈ 170 : 1，远在 04 实验的「背书临界点」之上）。
贪心解码能一字不差复述答案：

```
问：你叫什么名字？  →  我叫小明。
问：你喜欢什么？    →  我喜欢阅读和学习。
问：今天天气怎么样？ →  今天天气很好。
```

模型没见过真正的结束符，答完会接着自问自答——Ollama 里用 `stop "\n"` 截停。

## 工具链

- **llama.cpp 官方转换器**：`third_party/llama.cpp/` 是
  [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 的
  sparse clone（只取 `convert_hf_to_gguf.py` + `conversion/` + `gguf-py/`）。
  转换器会自动把 Q/K 权重做 RoPE 约定置换（HF NeoX ↔ llama.cpp），无需手工处理。
- **分词一致性的关键**：`tokenizer.py`（训练用）和 `output/hf/tokenizer.json`
  （推理用）都从同一份 `data/vocab.json` 生成；GGUF 里写的是
  `tokenizer.ggml.model = "llama"`（BPE 零合并 = 逐字查表，中文原样装下）。

## 上传 Hugging Face Hub（需要你本人的账号）

```bat
huggingface-cli login    REM 粘贴有 write 权限的 token
```

然后上传 `output/hf/`（HF 格式，别人可直接 `from_pretrained` 加载）：

```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path="output/hf", repo_id="<你的用户名>/mini-gpt")
```

GGUF 文件可以传到同一仓库（LM Studio / Ollama 用户可直接下载），或单独建
`<你的用户名>/mini-gpt-gguf` 仓库。

## 已验证的坑

1. 语料文件里不要放 `#` 注释——字符级分词会把注释也学进去，词表虚胖。
2. 转换器的 LLaMA 分词分支先尝试 sentencepiece，`pip install sentencepiece`
   后才能正常回退到 tokenizer.json（BPE）路径。
3. Windows 控制台直接传中文给 `ollama run` 容易乱码，用 `test_ollama.py` 走 HTTP API。

## 下一步（流程通了之后）

- 扩语料：100 → 1000 → 10000 条，观察「背书 → 学规律」的临界点是否复现；
- 加 BPE tokenizer（子词），对比同语料下的压缩率与生成质量；
- 指令微调（SFT）：让模型从「续写」变成「对话」；
- 量化实验：`--outtype q8_0`，对比 f16 的生成差异。
