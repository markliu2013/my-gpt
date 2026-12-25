# moneynote-gpt 操作手册（从训练到发布）

> 面向"照着做就能复跑一遍"的最小流程 SOP。
> 覆盖：**环境检查 → 语料 → 训练 → 本地生成验证 → 构建 release/ → Ollama 运行 → 上传 Hugging Face Hub → 发布后验证**。
> 文中命令与产物大小均为 2026-12-25 本机（Windows + Git Bash + CPU + Ollama 0.32.14）实测结果。
> 命令速查见 [COMMANDS.md](COMMANDS.md)，项目概览见 [README.md](README.md)。

---

## 0. 流程总览

| 步骤 | 做什么 | 命令 | 输入 | 输出 |
|---|---|---|---|---|
| 1 | 训练 | `../.venv/Scripts/python train.py` | `data/conversations.txt` | `checkpoint/tiny-gpt.pt` 等 |
| 2 | 本地生成验证 | `../.venv/Scripts/python generate.py --prompt "今天天气"` | `checkpoint/tiny-gpt.pt` | 终端文本输出 |
| 3 | 构建发布目录 | `../.venv/Scripts/python build_release.py` | checkpoint + `MODEL_CARD.md` + Ollama | `release/`（7 个文件）+ 自动校验 |
| 4 | Ollama 加载运行 | `ollama create moneynote-gpt -f Modelfile` / `ollama run ...` | `release/gguf/moneynote-gpt-f16.gguf` | 本地 Ollama 模型 `moneynote-gpt` |
| 5 | 上传 HF Hub | `../.venv/Scripts/python upload_hf.py` | `release/` + `HF_TOKEN` | `markliu2013/moneynote-gpt` 仓库 |

```
data/conversations.txt
        │ train.py
        ▼
checkpoint/tiny-gpt.pt ──► generate.py（本地验证）
        │ build_release.py
        ▼
release/ ──► ollama create / run（本地运行）──► upload_hf.py ──► Hugging Face Hub
```

前置约定：
- **所有命令都在项目根目录执行**（`build_release.py` 依赖相对路径读 `MODEL_CARD.md`）。
- Python 统一用父目录共享虚拟环境 `../.venv`，项目内不建 `.venv`；macOS/Linux 把 `../.venv/Scripts/python` 换成 `../.venv/bin/python`。
- 对外发布名统一 `moneynote-gpt`；训练内部名 `tiny-gpt.pt` 与语料**不上传**。

---

## 1. 环境与前置条件

### 1.1 检查清单

| 项目 | 要求 | 检查方式 |
|---|---|---|
| Python | 3.12（父目录 `../.venv`） | `../.venv/Scripts/python --version` |
| 依赖 | torch≥2.6、numpy、gguf、huggingface_hub、transformers≥5.0、safetensors | 见下方命令 |
| Ollama | 已安装、服务已启动、0.32+（支持 `create --quantize`） | `ollama --version`、`ollama list` |
| HF 账号 | 有 write 权限的 token（仅第 5 步需要） | https://huggingface.co/settings/tokens |
| 网络 | 能访问 `huggingface.co`（必要时配 `HTTPS_PROXY`） | `upload_hf.py --dry-run` 不联网，实际上传时验证 |

```bash
# 依赖自检
../.venv/Scripts/python -c "import torch, numpy, gguf, huggingface_hub, transformers, safetensors; print('ok')"

# 缺依赖时安装
../.venv/Scripts/python -m pip install -r requirements.txt
```

### 1.2 首次运行前的目录状态

```
data/conversations.txt   语料（已存在）
MODEL_CARD.md            模型卡源文件（已存在）
Modelfile                Ollama 导入配置（已存在）
checkpoint/              训练产物目录（可空）
release/                 发布产物目录（可空，内容全部由 build_release.py 生成）
```

---

## 2. 准备语料（仅在需要改数据时）

- 文件：`data/conversations.txt`，UTF-8，无 BOM。
- 格式：**一行一篇文档**（一句话/一行对话），每行末尾由程序自动追加 EOS，不要自己写 `<|endoftext|>`。
- 当前规模：60 行 / 1,441 字节 = 1,441 token（字节级分词：中文 1 字 = 3 token，上限 64 token ≈ 21 个汉字）。
- 改语料后只需重跑第 3 步训练（以及其后的 4、5、6 步）。

---

## 3. 训练

```bash
../.venv/Scripts/python train.py
```

- 随机初始化（不加载任何预训练权重），AdamW，默认 600 步，CPU 约 5 秒。
- 常用参数：`--steps 1000`、`--lr 0.001`、`--data`、`--out`、`--seed 42`（完整参数表见 COMMANDS.md §1）。
- 成功标志：
  - 终端打印 `model params: 120,640`、`corpus tokens: 1441`、`loss` 持续下降，最后打印 `saved checkpoint to checkpoint\tiny-gpt.pt`；
  - 末尾打印 `--- samples ---`，各 prompt 能续写出通顺句子。
- 产物（`checkpoint/`）：

| 文件 | 说明 |
|---|---|
| `tiny-gpt.pt` | 权重 + 模型配置 + 步数 + 最终 loss（约 492 KB） |
| `loss.csv` | 每 `eval_interval` 步记录一次 loss |
| `samples.txt` | 训练结束时 5 个固定前缀的采样结果 |
| `vocab.json` / `merges.txt` / `tokenizer_config.json` / `special_tokens_map.json` | 词表相关（训练产物副本） |

本机实测（600 步）：loss `5.577 → 0.102`（第 50 步 1.98、150 步 0.68、300 步 0.19、600 步 0.102），训练耗时约 4.8 秒。
训练结束时 `samples.txt` 实测：

```
[今天天气] -> 今天天气很好。
[人工] -> 人工智能是什么？
[我叫] -> 我叫小明。
[你喜欢] -> 你喜欢什么？
[你好] -> 你好！很高很兴认识你。
```

> 验收标准：loss 明显下降（本语料应 < 0.2），且 samples 基本是语料里的通顺句子。

---

## 4. 本地生成验证（验证保存/加载链路）

```bash
../.venv/Scripts/python generate.py --prompt "今天天气"
```

- 默认读 `checkpoint/tiny-gpt.pt`，`--max-new-tokens 64 --temperature 0.8 --top-k 40 --seed 0`。
- **prompt 必须用行前缀/半句**（`今天天气`、`人工`、`我叫`、`你喜欢`、`你好`）；用完整句会立刻预测 EOS 而输出为空。
- 实测：`今天天气` → `今天天气很好。`；`人工` → `人工智能是计算机科学的一个重要领域。`；`我叫` → `我叫小明。`
- 这一步不产出文件，只确认 checkpoint 能被独立加载并生成。

---

## 5. 构建发布目录 `release/`（上传用）

```bash
../.venv/Scripts/python build_release.py
```

> 前置：Ollama 服务已启动（量化步骤会调用 `ollama create --quantize q4_K_M`，并用一个临时模型名 `moneynote-gpt-q4build-<pid>` 中转，结束后自动删除）。

脚本内部依次完成 6 件事：

1. 读 `checkpoint/tiny-gpt.pt` → 写 `release/model.safetensors`（fp32；4 个 Linear 权重转置为 HF Conv1D 布局、键名加 `transformer.` 前缀、去掉与 `wte` 共享的 `lm_head.weight`）；
2. 写 `release/config.json`（HF `GPT2LMHeadModel` 配置）；
3. 写 `release/tokenizer.json` 与 `tokenizer_config.json`（字节级 GPT-2 分词器，`tokenizer_class=GPT2TokenizerFast`，`model_max_length=64`）；
4. 写 `release/gguf/moneynote-gpt-f16.gguf`（`arch=gpt2`，2D 权重 F16、1D 张量 F32，写入占位 merge）；
5. 用临时 Ollama 模型执行 `--quantize q4_K_M`，从 Ollama blob 复制出 `release/gguf/moneynote-gpt-q4_k_m.gguf`；
6. 复制 `MODEL_CARD.md` → `release/README.md`，然后自动校验。

产物清单（= Hugging Face 仓库根目录）：

| 文件 | 实测大小 | 说明 |
|---|---|---|
| `README.md` | 6.6 KiB | 模型卡（`MODEL_CARD.md` 的副本） |
| `config.json` | 456 B | HF GPT-2 配置 |
| `tokenizer.json` | 5,399 B | 分词器（生成） |
| `tokenizer_config.json` | 343 B | 分词器配置 |
| `model.safetensors` | 485,192 B | fp32 原始权重，28 个张量 |
| `gguf/moneynote-gpt-f16.gguf` | 250,752 B | F16 GGUF |
| `gguf/moneynote-gpt-q4_k_m.gguf` | 111,136 B | Ollama 量化的 Q4_K_M 预设（因 n_embd=64 实际为 Q4_K/Q6_K/Q5_0/Q8_0 混合） |

成功标志（终端最后几行应类似）：

```
verify: tokenizer encode/decode matches ByteTokenizer
verify: GPT2LMHeadModel logits match (max abs diff 2.4e-06), params 120,640
verify: moneynote-gpt-f16.gguf arch=gpt2 name=moneynote-gpt types={'F16': 10, 'F32': 18}
verify: moneynote-gpt-q4_k_m.gguf arch=gpt2 name=moneynote-gpt types={'F16': 1, 'F32': 18, 'Q4_K': 1, 'Q5_0': 5, 'Q6_K': 1, 'Q8_0': 2}
release ready: ...\release
```

验收标准（三条都过才算成功）：
- `GPT2LMHeadModel` 加载 logits 与自实现模型最大差 < 1e-3（实测 2.4e-6），参数量 120,640；
- `AutoTokenizer` 编解码与 `ByteTokenizer` 完全一致；
- 两个 GGUF 均 `arch=gpt2`、`name=moneynote-gpt`，张量类型统计与上表一致（f16：F16 10 + F32 18）。

> 只想要 F16 GGUF 时可单独运行 `../.venv/Scripts/python export_gguf.py`，一般不用。

---

## 6. Ollama 加载与运行

```bash
ollama create moneynote-gpt -f Modelfile   # 首次构建，或每次重跑 build_release.py 之后都要重新执行
ollama list                                # 应看到 moneynote-gpt
ollama run moneynote-gpt "今天天气"         # 非交互：只输出续写 → 很好。
```

- `Modelfile` 默认 `FROM ./release/gguf/moneynote-gpt-f16.gguf`，`TEMPLATE "{{ .Prompt }}"`，`temperature 0.8`、`top_k 40`、`num_ctx 64`。
- 换量化版：把 `Modelfile` 第一行改成 `FROM ./release/gguf/moneynote-gpt-q4_k_m.gguf`，再 `ollama create moneynote-gpt -f Modelfile`（实测 q4 输出同样为 `很好。`）。
- 交互式：`ollama run moneynote-gpt`（`/exit` 退出）。
- API 查看干净 JSON 输出：

```bash
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"moneynote-gpt","prompt":"今天天气","stream":false}'
```

- 管理：`ollama show moneynote-gpt`（架构 gpt2 / 121K / 64 context / quantization）、`ollama rm moneynote-gpt`（只删 Ollama 里的模型，不删 `release/`）、`ollama serve`（服务没起时手动启动）。

验收标准：`ollama run moneynote-gpt "今天天气"` 输出 `很好。`；`ollama show` 显示 `architecture gpt2`、`context length 64`。

> 注意：`ollama create` 会把 GGUF **复制进 Ollama 存储**，所以每次重新 `build_release.py` 后必须重新 `ollama create` 才会生效。

---

## 7. 上传 Hugging Face Hub

### 7.1 准备凭据（二选一，推荐方式 A）

```bash
# 方式 A：交互式登录，凭据缓存到本机（不落明文到脚本/仓库）
../.venv/Scripts/hf.exe auth login

# 方式 B：环境变量（只对当前终端有效）
#   Git Bash / Linux : export HF_TOKEN=hf_xxx
#   Windows CMD      : set HF_TOKEN=hf_xxx
#   PowerShell       : $env:HF_TOKEN="hf_xxx"
```

- token 需 **Write** 权限，且能写 `markliu2013/moneynote-gpt`。
- 安全提醒：不要把 token 写进任何文件或提交到仓库；若 token 曾在聊天/终端日志/截图中明文出现，去 HF 设置页撤销并重新生成。
- 常见坑：在 CMD 里写 `env=HF_TOKEN=...` 是无效的（会赋值给名为 `env` 的变量），请用上面的写法。

### 7.2 预检 + 上传

```bash
../.venv/Scripts/python upload_hf.py --dry-run   # 只校验 release/ 7 个必需文件并打印清单，不登录、不联网
../.venv/Scripts/python upload_hf.py             # 正式上传
```

- 默认：仓库 `markliu2013/moneynote-gpt`、目录 `release/`、日志 `upload_hf.log`（追加写入）。
- 可选参数：`--repo-id`（或环境变量 `HF_REPO_ID`）、`--export-dir`、`--private`、`--log-file`。
- 脚本流程（终端会打印 `[1/6]`…`[6/6]`）：
  1. 检查本地 7 个必需文件（缺任意一个直接报错并提示先跑 `build_release.py`），忽略 `.gitkeep`；
  2. 读取 token（`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` → 缓存）；
  3. `whoami` 验证账号；
  4. `create_repo(exist_ok=True)` 检查/创建仓库；
  5. 逐文件上传，每个文件一个 commit，打印耗时/速度；
  6. 回读远端文件列表并逐个核对字节数。
- 网络调用超过 5 秒会打印 `仍在进行中（已耗时 Ns）` 心跳；失败后重跑会重新提交全部文件（幂等覆盖）。
- 成功标志（实测 7 个文件全部 `OK`）：

```
[5/6] 开始上传 7 个文件（逐文件提交，每个文件一个 commit）...
[6/6] 校验远端文件 ...
  OK  config.json / gguf/... / model.safetensors / README.md / tokenizer.json / tokenizer_config.json
全部 7 个文件校验通过
上传完成: https://huggingface.co/markliu2013/moneynote-gpt
```

- 上传后访问：https://huggingface.co/markliu2013/moneynote-gpt
- 上传内容仅推理文件，**不含** `checkpoint/`、`data/`、源码；`release/` 与 `checkpoint/` 已被 `.gitignore` 忽略。

---

## 8. 发布后验证

1. 浏览器打开仓库页，确认 7 个文件 + 自动生成的 `.gitattributes` 存在，模型卡显示正常。
2. 用 `transformers` 从远端直接加载权重验证：

```python
from transformers import AutoTokenizer, GPT2LMHeadModel

repo = "markliu2013/moneynote-gpt"
tok = AutoTokenizer.from_pretrained(repo)
model = GPT2LMHeadModel.from_pretrained(repo)   # 或首次先下载 gguf 用 Ollama 验证
ids = tok("今天天气", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0]))
```

3. 用 Ollama 从下载的 GGUF 验证（或在 LM Studio 里导入 `gguf/moneynote-gpt-q4_k_m.gguf`）：
   - 上下文长度必须设 **64**，不要调大（`wpe` 只有 64 行）；
   - 用纯补全 / 关闭对话模板，直接输入半句前缀（如 `今天天气`），不要用聊天模板或系统提示；
   - LM Studio 建议 Temperature 0~0.1、Repeat Penalty 1.0，并把 Settings → Chat → AI-generated Chat Names 设为 Never（否则后台命名请求会超过 64 token 触发 400）。

---

## 9. 一键复跑（从训练到导入 Ollama）

```bash
../.venv/Scripts/python train.py && \
../.venv/Scripts/python build_release.py && \
ollama create moneynote-gpt -f Modelfile && \
ollama run moneynote-gpt "今天天气"
# 上传单独执行（需先配好 token）
../.venv/Scripts/python upload_hf.py
```

---

## 10. 改了什么之后要重跑哪些步骤

| 改动 | 需要重跑 |
|---|---|
| 只改语料 `data/conversations.txt` | 3 训练 → 4 生成验证 → 5 构建 release → 6 `ollama create` → 7 上传 |
| 改模型结构 / 超参（`config.py`、`model.py`） | 同上（模型卡中架构、参数量、loss 等数字需同步更新 `MODEL_CARD.md`） |
| 只改 `MODEL_CARD.md` | 5 构建 release（重新复制 README）→ 7 上传（无需重训；Ollama 模型不受影响） |
| 改对外模型名（`config.py` 的 `MODEL_NAME`） | 5 构建 release → 6 改 `Modelfile` 路径并 `ollama create` 新名字 → 7 上传（`upload_hf.py` 必需文件名随 `MODEL_NAME` 变化） |
| 只重新上传、没改产物 | 7 上传 |

---

## 11. 常见故障排查

| 现象 | 原因 / 处理 |
|---|---|
| `ollama create` 报找不到文件 / 输出为空 | 在项目根目录执行；prompt 用行前缀（完整句会立即 EOS） |
| `unsupported types: dst: f32, src0: f32, src1: f16` | GGUF 中 1D 张量被写成 F16；保持 `export_gguf.py` 里 1D 张量 F32 |
| `cannot find tokenizer merges in model file` | `tokenizer.ggml.merges` 不能为空，保留脚本写入的占位 merge `"\u0100 \u0100"` |
| `build_release.py` 报 `ollama quantize failed` | Ollama 未启动或版本 < 0.32；先 `ollama serve` / 升级；临时模型 `moneynote-gpt-q4build-<pid>` 会自动清理，残留可 `ollama rm` |
| `build_release.py` 报 `GPT2LMHeadModel logits match` 失败 | safetensors 转换有误：检查 4 个 Linear 权重转置、`transformer.` 前缀、去掉 `lm_head.weight` |
| `upload_hf.py` 报缺少必需文件 | 先运行 `../.venv/Scripts/python build_release.py` |
| `upload_hf.py` 报未找到 token / `whoami` 401 | 设置 `HF_TOKEN` 或 `hf auth login`；token 需 write 权限；检查代理/网络 |
| 上传中途失败 | 看 `upload_hf.log` 定位文件；重跑脚本即可（会覆盖已上传文件） |
| `generate.py` / Ollama 采样出 `�` 或重复乱句 | prompt 不在语料分布内，或采样温度过高；换语料行前缀、降温度（0~0.1）、`top_k` 调小 |
| `ollama rm` 后 `run` 不到 | 重新 `ollama create moneynote-gpt -f Modelfile`（`release/` 中的 GGUF 仍在） |

---

## 12. 已知限制（当前阶段一）

- 模型仅 120,640 参数，语料 60 行，只会复述语料里的句子，不是可用的对话助手。
- 字节级分词：中文 1 字 = 3 token，上下文 64 token ≈ 21 个汉字；仅支持前缀续写，不支持问答/聊天模板。
- `moneynote-gpt-q4_k_m.gguf` 文件名沿用 Q4_K_M 预设，但因 `n_embd=64` 不满足 K-quant 256 分块，实际为混合量化（Q4_K / Q6_K / Q5_0 / Q8_0 / F16 / F32）。
- 后续（阶段二/三）：扩语料（100–500 → 1k–10k 条）→ 调大模型规模/层数/头数 → 指令微调（届时需按聊天格式重训并写入 `tokenizer.chat_template`）。
