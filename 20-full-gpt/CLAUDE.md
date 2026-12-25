# 20-full-gpt — 自己训练一个迷你 GPT，发布到网站，让 LM Studio 搜得到

> 目标：完整走通一次大模型的生命周期，而不是下载别人的模型来微调：
> **语料 → Tokenizer → 随机初始化 → 训练 → 保存 Hugging Face 格式 → 转 GGUF → Ollama 加载运行 → 发布到 Hugging Face → LM Studio 搜索到并运行**。

本文件只记录这个任务自己的目标、方案、关键配置与进度。

---

## 1. 任务与边界

- **从零开始训练**：模型权重随机初始化，不加载 Qwen2.5 的预训练权重。
- **只借两样东西**：
  - `Qwen2` 架构定义（`Qwen2Config` / `Qwen2ForCausalLM`），保证 llama.cpp 能转 GGUF；
  - `Qwen2.5` 的 Tokenizer（只下载分词器文件，不下载权重）。
- **目标不是通用助手**：先训练一个约 40M 参数、能验证完整流程的迷你 GPT。
- **最终要能被别人找到**：把 GGUF 发布到 Hugging Face 网站（公开模型仓库），
  让 **LM Studio 的模型搜索**能搜到、下载并运行。
- **硬件限定**：纯 CPU（i7-12700 / 32GB / 无独显），所有规模都要压到 CPU 能跑完。

### 各组件管什么（不要混淆）

| 组件 | 职责 |
|---|---|
| PyTorch | 训练模型（前向、Loss、反向传播、更新参数） |
| GGUF | 模型文件的存储格式（权重 + 元数据），供推理引擎加载 |
| Ollama | 本地模型管理 + 运行推理；**不是训练框架** |
| Hugging Face | 模型托管网站：上传 GGUF 与模型卡，供 LM Studio 搜索/下载 |
| LM Studio | 桌面推理客户端：搜索 Hugging Face 上的 GGUF 模型、下载、对话 |

---

## 2. 环境

> 路径约定：本项目所有命令与配置只写**相对路径**，不写死盘符或用户名。
> 假定仓库根目录下有 `.venv`，本目录为 `20-full-gpt`，命令默认在本目录下执行；
> 换机器时只要目录结构一致，或把 `.venv` 路径换成你自己的虚拟环境即可。

| 项目 | 值 |
|---|---|
| 系统 | Windows 11，命令默认 Windows CMD |
| CPU / 内存 | Intel i7-12700（12 核 20 线程）/ 32 GB |
| GPU | 无独显，纯 CPU |
| Python | `..\.venv\Scripts\python.exe`（仓库根目录 `.venv`，Python 3.12，PyTorch 2.15.0+cpu） |
| 本目录 | `.`（相对位置：仓库根目录下的 `20-full-gpt\`） |
| Git | 2.55.0 已安装 |
| Ollama | 已安装，`ollama` 命令在 PATH 中可用（安装目录随机器而异，不写死） |
| LM Studio | 本机用户目录下已有 `.lmstudio`（使用痕迹），客户端路径与版本待确认 |
| Hugging Face | 上传需要用户自己的账号与访问令牌（token），不要在脚本里硬编码 |

依赖现状（2026-12-25 检查）：

- 已装：`torch`
- 待装：`transformers`、`datasets`、`accelerate`、`tokenizers`（`safetensors` 随 transformers 带入）；发布还需要 `huggingface_hub`（提供 `hf` 命令）
- 待做：克隆 `llama.cpp`（用于 HF → GGUF 转换）

安装命令（在本目录下执行）：

```cmd
..\.venv\Scripts\python.exe -m pip install transformers datasets accelerate tokenizers huggingface_hub
```

> 首次运行 `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")` 需要联网下载分词器；
> 若 Hugging Face 直连失败，再考虑镜像或本地已有缓存，不要为此绕远路。

---

## 3. 模型配置（建议初始值）

| 项 | 值 | 说明 |
|---|---|---|
| 架构 | `Qwen2ForCausalLM(Qwen2Config)` | 随机初始化，不用 `from_pretrained` 加载权重 |
| Tokenizer | `Qwen/Qwen2.5-0.5B-Instruct` | 词表约 15 万，词表大小 = 模型输出维度 |
| `hidden_size` | 256 | 每个 Token 的向量维度 |
| `intermediate_size` | 704 | FFN 中间维度 |
| `num_hidden_layers` | 4 | Transformer Block 数量 |
| `num_attention_heads` | 4 | 每层 4 个注意力头 |
| `num_key_value_heads` | 2 | GQA，每 2 个 Q 头共享 1 组 K/V |
| `max_position_embeddings` | 512 | 上下文长度 |
| `tie_word_embeddings` | `True` | 输入 Embedding 与输出投影共享权重 |
| 其它 token id | `bos/eos/pad = tokenizer` 对应值 | `pad_token = eos_token` |

### 关于参数量

`vocab_size × hidden_size ≈ 151936 × 256 ≈ 38.9M`，而 4 层 Transformer 大约只有 5～6M。
**这个模型 80% 以上的参数都在 Embedding 里**——这是小 hidden_size + 大词表的必然结果，后面分析参数量时要记住。

初始 Loss 基线：随机猜词表里任意一个 Token，交叉熵约为 `ln(vocab_size) ≈ ln(151936) ≈ 11.9`。
训练后 Loss 明显低于 11.9，才说明模型学到了语料中的统计规律。

---

## 4. 目录规划（按步骤编号，每个脚本可单独运行）

```text
20-full-gpt/
├── CLAUDE.md                 # 本文件：任务说明与进度
├── README.md                 # 实验记录与结论（有结果后再写）
├── requirements.txt
├── data/
│   ├── train.txt             # 训练语料
│   └── val.txt               # 验证语料（观察是否过拟合）
├── 01_prepare_data.py        # 准备/切分语料，统计 Token 数
├── 02_check_tokenizer.py     # 验证 Tokenizer 只加载分词器、编解码往返
├── 03_init_model.py          # 构造 Qwen2Config + 随机初始化，打印参数量
├── 04_train.py               # 训练循环 + 保存 HF 格式（output/tiny-qwen/）
├── 05_plot_loss.py           # 画 train/val Loss 曲线
├── 06_export_gguf.md         # llama.cpp 转换命令与结果记录
├── 07_publish_hf.md          # Hugging Face 建仓库、上传 GGUF 与模型卡
├── 08_lmstudio.md            # LM Studio 搜索、下载、运行验收记录
├── MODEL_CARD.md             # 上传用的模型卡（说明这是从零训练的小模型）
├── Modelfile                 # Ollama 导入配置
└── output/
    └── tiny-qwen/            # Hugging Face 格式：model.safetensors、config.json、tokenizer*
    tiny-qwen.gguf            # 转换产物，上传到 Hugging Face 的文件
```

> 以上是计划，实际以创建出来的文件为准；新增文件继续按编号顺延。

### 语料从哪来

- 起步：先按原始方案用几句演示文本 `data/train.txt`，只用来**验证流程能跑通**；
  注意演示语料连一个 512 Token 的完整块都凑不满，训练前必须确认样本数 > 0。
- 正式：训练出"能看出规律"的模型需要更多文本，可复用 `../04-char-gpt/data/` 下的《西游记》语料
  （`xiyouji_100k.txt`、`xiyouji_full.txt` 等），并切出独立验证集。

---

## 5. 实施步骤与验收点

每个步骤都要能独立运行、有明确输出，再进入下一步。

### 步骤 1：数据准备 `01_prepare_data.py`

- 读取原始文本，清洗、切分 `train.txt` / `val.txt`。
- 用 Tokenizer 统计 Token 总数，估算能切出多少个 `max_length=512` 的训练块。
- 验收：打印语料字符数、Token 数、训练样本数、验证样本数；样本数不能为 0。

### 步骤 2：Tokenizer 自检 `02_check_tokenizer.py`

- `AutoTokenizer.from_pretrained(...)`，设置 `pad_token = eos_token`。
- `encode → decode` 往返一致；查看 `vocab_size`、`bos/eos/pad` id、中文句子的 Token 数。
- 验收：打印词表大小和一句中文的 Token 序列；明确"这里只下载了分词器，没有加载权重"。

### 步骤 3：模型初始化 `03_init_model.py`

- `Qwen2Config(...)` → `Qwen2ForCausalLM(config)`。
- 打印总参数量、可训练参数量、Embedding 参数占比。
- 验收：总参数约 40M 量级，无网络下载权重。

### 步骤 4：训练 `04_train.py`

- 数据：`TextDataset`（或 `datasets` 的 `group_texts`）把语料切成定长块。
- `DataCollatorForLanguageModeling(tokenizer, mlm=False)` → 因果语言建模（预测下一个 Token）。
- 先用 `Trainer` + `TrainingArguments` 跑通流程（`mlm=False`），保留 `logging_steps`、`eval_strategy`、`save_strategy`。
- CPU 起步参数建议：`per_device_train_batch_size=1~2`、`max_length` 先 128～256、先跑几十步确认 Loss 下降，再放大。
- 保存：`model.save_pretrained("output/tiny-qwen")` + `tokenizer.save_pretrained("output/tiny-qwen")`。
- 验收：Loss 从约 11.9 开始明显下降；`output/tiny-qwen/` 下有 `config.json`、`model.safetensors`、tokenizer 文件。

### 步骤 5：Loss 曲线与自检 `05_plot_loss.py`（及生成测试）

- 画 train / val Loss 随步数变化，观察下降与过拟合（train 降、val 不降或回升）。
- 用 `AutoModelForCausalLM.from_pretrained("output/tiny-qwen")` 加载**自己训练出来的**权重，
  输入 `"人工智能是"` 之类的提示生成几十个字。
- 验收：能看到 Loss 曲线；HF 格式能重新加载并生成文本。

### 步骤 6：HF → GGUF `06_export_gguf.md`

- 把 llama.cpp 克隆到仓库根目录（与 `20-full-gpt` 平级，相对本目录为 `..\llama.cpp`），以下命令仍在 `20-full-gpt` 下执行：

```cmd
git clone https://github.com/ggml-org/llama.cpp ..\llama.cpp
..\.venv\Scripts\python.exe -m pip install -r ..\llama.cpp\requirements.txt
```

- 转换（不切换目录，直接指定输出路径）：

```cmd
..\.venv\Scripts\python.exe ..\llama.cpp\convert_hf_to_gguf.py output\tiny-qwen ^
    --outfile tiny-qwen.gguf ^
    --outtype f16
```

- 先转 F16，不急着量化；模型很小，优先保证转换成功。
- 验收：生成本目录下 `tiny-qwen.gguf`，记录文件大小和转换日志。

### 步骤 7：Ollama 加载运行 `Modelfile`

```text
FROM ./tiny-qwen.gguf

TEMPLATE """{{ .Prompt }}"""

PARAMETER temperature 0.7
PARAMETER num_ctx 512
```

```cmd
ollama create tiny-qwen -f Modelfile
ollama list
ollama run tiny-qwen "人工智能是"
```

- 验收：`ollama list` 能看到 `tiny-qwen`；输入提示后能输出文字。
- 若 `ollama create` 对 `TEMPLATE` 报语法/弃用问题，记录报错并调整（可删除 TEMPLATE 用默认模板，或换新版模板语法）。

### 步骤 8：发布到 Hugging Face `07_publish_hf.md`

- 前提：用户已登录 Hugging Face 账号并准备有写权限的 token（由用户本人完成登录，不把 token 写进文件）。
- 登录：

```cmd
..\.venv\Scripts\python.exe -m pip install -U huggingface_hub
..\.venv\Scripts\python.exe -m hf auth login
```

- 新建**公开**模型仓库（名称示例 `tiny-qwen-gguf`；不要冒充 Qwen 官方模型）：

```cmd
..\.venv\Scripts\python.exe -m hf repo create 你的HF用户名/tiny-qwen-gguf --repo-type model
```

- 上传 GGUF 与模型卡：

```cmd
..\.venv\Scripts\python.exe -m hf upload 你的HF用户名/tiny-qwen-gguf tiny-qwen.gguf tiny-qwen.gguf
..\.venv\Scripts\python.exe -m hf upload 你的HF用户名/tiny-qwen-gguf MODEL_CARD.md README.md
```

- `MODEL_CARD.md → README.md` 要写清：从零随机初始化训练、迷你模型（约 40M）、训练语料、限制、
  以及 `tags: [gguf, llama.cpp]` 等元数据，方便检索。
- 验收：仓库页面公开可访问；Files 里能看到 `tiny-qwen.gguf`；`README.md` 正确渲染。

### 步骤 9：LM Studio 搜索并运行 `08_lmstudio.md`

- 打开 LM Studio → Discover / Search，搜索模型名 `tiny-qwen` 或 `你的HF用户名/tiny-qwen-gguf`。
- 能搜到后下载 → 加载（上下文设为 512）→ 输入 `"人工智能是"` 生成。
- 验收：LM Studio 搜索结果里能找到该模型，下载成功并能对话生成。
- 搜不到时依次检查：仓库是否为公开、根目录/extensions 下是否真的有 `.gguf`、模型卡是否已带 gguf 标签、
  索引有延迟（等待后重试）；也可先用 LM Studio 本地加载 `tiny-qwen.gguf` 验证模型本身可用。

---

## 6. 观察什么

不要只看"能不能回答问题"，重点看三件事：

1. **Loss 是否下降**：从 `≈ ln(vocab_size) ≈ 11.9` 往下走，说明学到了训练语料的统计规律；
   不下降先查数据/标签错位/学习率，不要急着换模型。
2. **是否过拟合**：train Loss 一路降、val Loss 不降甚至回升，说明模型在"背语料"。
3. **生成内容**：在提示后是否出现与训练语料相关的片段、词语搭配；小模型 + 少语料下"胡言乱语"是正常的。

---

## 7. 后续三阶段实验

- **实验一（当前）**：跑通全流程——随机初始化 → 训练 → Loss 曲线 → 保存 → GGUF → Ollama → 发布 Hugging Face → LM Studio 搜索到并运行。
- **实验二（参数对照）**：4 层 vs 8 层、hidden 256 vs 512、4 头 vs 8 头、不同语料规模，
  对比参数量、训练耗时、Loss、生成效果。
- **实验三（变成助手）**：加入指令/问答数据，按对话格式训练（SFT），用 Ollama 对话测试。
  先理解预训练与指令微调的区别，再动手。

---

## 8. 注意事项 / 易错点

- 训练代码里**绝对不能**对 `Qwen2ForCausalLM` 用 `from_pretrained` 加载预训练权重；只有 Tokenizer 允许 `from_pretrained`。
- `pad_token_id` 必须设置（`pad_token = eos_token`），否则 batch padding 会报错或算错 Loss。
- `DataCollatorForLanguageModeling(..., mlm=False)`，否则会变成掩码语言模型，不是 GPT。
- 演示语料太少时，512 长度切不出样本：先减小 `max_length` 或换更长语料。
- 转 GGUF 时 `output/tiny-qwen/` 必须包含完整 tokenizer 文件（`tokenizer.json`、`tokenizer_config.json` 等）。
- 所有命令默认在 `20-full-gpt` 目录下用 `..\.venv\Scripts\python.exe` 执行。
- 模型权重、GGUF 文件体积大，若后续初始化 git 仓库，把它们加入 `.gitignore`。
- 发布到 Hugging Face：仓库必须**公开**（私有/受限仓库 LM Studio 搜不到）；文件名用 `.gguf` 后缀；
  模型卡必须如实说明"从零训练的 ~40M 迷你模型，非 Qwen 官方权重"，避免和 Qwen2.5 混淆。
- 上传 token 属于凭据，不写入代码、CLAUDE.md 或提交到仓库。

---

## 9. 进度

- [x] 创建目录 `20-full-gpt/`，编写本文件。
- [ ] 安装 `transformers / datasets / accelerate / tokenizers`。
- [ ] 准备语料并统计 Token 数（`data/train.txt`、`data/val.txt`）。
- [ ] Tokenizer 自检。
- [ ] 随机初始化模型并核对参数量。
- [ ] 训练并保存 HF 格式模型到 `output/tiny-qwen/`。
- [ ] 画 Loss 曲线 + HF 加载生成自检。
- [ ] 克隆 llama.cpp 并完成 GGUF 转换。
- [ ] 编写 `Modelfile`，`ollama create` 并用 `ollama run` 测试。
- [ ] 写 `MODEL_CARD.md`，在 Hugging Face 创建公开仓库并上传 `tiny-qwen.gguf`。
- [ ] 在 LM Studio 中搜索到 `tiny-qwen`，下载、加载并生成验证。
- [ ] 写 `README.md` 汇总实验结果与发布链接。
